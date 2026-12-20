"""Paired GH200 first-call/steady sweep and Qwen decode placement experiment."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import fcntl
import gc
import json
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
from time import monotonic, perf_counter_ns
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("THESIS_SWEEP_ROOT", HERE.parents[1]))
OUTPUTS = REPO / "thesis/outputs"
QWEN_SOURCE = REPO / "thesis/qwen_sparsity"
MATRIX_SOURCE = REPO / "thesis/microbenchmarks/sparse_device_sweep"
SIZES = (64, 128, 256, 512, 768, 1024, 1536, 1792, 2048, 2560, 3072, 4096)
SPARSE_SIZES = (256, 512, 1024, 2048, 4096)
DENSITIES = ((20, 100), (10, 100), (5, 100), (100, 20), (100, 10), (100, 5), (10, 10), (5, 5))
LAYERS = (1, 2)
ROWS = (1, 32, 256, 1024)
DEVICES = ("grace", "hopper")
PATHS = ("hopper_original", "hopper_threshold_dense", "hopper_threshold_csr", "grace_threshold_csr")
MODES = (*PATHS[:3], "grace_layer_1", "grace_layer_2", "grace_both")
THRESHOLD = 0.001
QUALITY_MARGIN = 0.05  # nats/token against the baseline greedy continuation
ROUTING_RATIO = 0.90


def write_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, allow_nan=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def grid(smoke=False):
    sizes = (64, 128) if smoke else SIZES
    yield from ((n, 100, 100, "dense") for n in sizes)
    for n in ((64,) if smoke else SPARSE_SIZES):
        for a, b in DENSITIES:
            yield n, a, b, "dense"
            yield n, a, b, "csr_a" if b == 100 else "csr_b" if a == 100 else "csr_both"


def design(smoke):
    return {"smoke": smoke, "blocks": 1 if smoke else 20, "warmups": 1 if smoke else 5,
            "samples": 2 if smoke else 10, "rows": (1, 32) if smoke else ROWS,
            "contexts": (1024,) if smoke else (1024, 8192), "prompts": 2 if smoke else 24,
            "tokens": 4 if smoke else 32, "threads": 16, "threshold": THRESHOLD,
            "quality_margin": QUALITY_MARGIN, "routing_ratio": ROUTING_RATIO}


def counts(d):
    repeat = 1 + d["warmups"] + d["samples"]
    synth = len(list(grid(d["smoke"]))) * len(DEVICES) * d["blocks"]
    replay = len(d["rows"]) * len(LAYERS) * len(PATHS) * d["blocks"]
    qwen = len(d["contexts"]) * d["prompts"]
    return {"synthetic_workers": synth, "synthetic_calls": synth * repeat,
            "replay_blocks": replay, "replay_calls": replay * repeat,
            "timed_calls": (synth + replay) * (1 + d["samples"]),
            "generations": qwen * len(MODES), "quality_passes": qwen * 2}


def seconds(start):
    return (perf_counter_ns() - start) * 1e-9


class Progress:
    def __init__(self, name, total):
        self.name, self.total = name, total
        self.start = monotonic()
        self.new = 0
        self.last = self.start

    def show(self, done, label, fresh=True):
        now = monotonic()
        self.new += int(fresh)
        if now - self.last < 4 and done != self.total and done != 1:
            return
        self.last = now
        fill = int(24 * done / self.total)
        eta = (now - self.start) / self.new * (self.total - done) if self.new else None
        eta_text = f" | stage ETA {eta / 60:.1f} min" if eta is not None else ""
        print(f"[{('#' * fill).ljust(24, '-')}] {self.name} {done}/{self.total} {label}{eta_text}", flush=True)


def compute_sample(call, sync, diagnostics=None):
    sync()
    started = perf_counter_ns()
    result = call(diagnostics)
    sync()
    return result, seconds(started)


def timed_block(call, sync, warmups, samples, verify):
    result, cold = compute_sample(call, sync)
    verify(result)
    del result
    warm, stages = [], {}
    for i in range(warmups + samples):
        result, elapsed = compute_sample(call, sync, stages if i == 0 else None)
        if i >= warmups:
            warm.append(elapsed)
        if i == warmups + samples - 1:
            verify(result)
        del result
    return {"first_s": cold, "warm_s": warm, "diagnostic_s": stages}


@contextmanager
def phase(report, name, sync=None):
    if report is None:
        yield
        return
    if sync is not None:
        sync()
    started = perf_counter_ns()
    yield
    if sync is not None:
        sync()
    report[name] = seconds(started)


def validate_output(result, expected, exact=False):
    import torch
    actual = result.float().cpu()
    want = expected.float().cpu()
    if tuple(actual.shape) != tuple(want.shape) or not torch.isfinite(actual).all().item():
        raise RuntimeError("Output shape mismatch or non-finite output")
    if exact:
        if not torch.equal(actual, want):
            raise RuntimeError("Synthetic output differs from the exact integer reference")
        return
    err = actual - want
    rms = float(err.square().mean().sqrt() / want.square().mean().sqrt().clamp_min(1e-8))
    max_error = float(err.abs().max())
    if rms > 0.01 or max_error > 0.02 * float(want.abs().max()) + 0.001:
        raise RuntimeError(f"BF16 output outside tolerance: normalized RMS={rms:g}, max error={max_error:g}")


def synthetic(n, da, db, form, device, seed, d):
    import numpy as np
    from scipy.sparse import csr_matrix, issparse
    import torch
    sys.path.insert(0, str(MATRIX_SOURCE))
    from worker import matrix

    torch.set_num_threads(d["threads"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    a = matrix(np, n, n, da, np.random.default_rng(seed))
    b = matrix(np, n, n, db, np.random.default_rng(seed + 10007))
    # The reference is only computed after the first timed call. Keeping the full
    # exact reference validates all elements, including results from CSR×CSR.
    expected = None

    def verify(result):
        nonlocal expected
        if expected is None:
            expected = torch.from_numpy(a @ b)
        validate_output(result, expected, exact=True)

    b_gpu = torch.from_numpy(b).cuda()
    sync = torch.cuda.synchronize
    if device == "grace":
        weight = csr_matrix(a) if form in ("csr_a", "csr_both") else a.T.copy() if form == "csr_b" else a
        activation = torch.empty((n, n), dtype=torch.float32)
        out = torch.empty_like(b_gpu)

        def call(report):
            with phase(report, "to_grace", sync):
                activation.copy_(b_gpu)
            with phase(report, "packing"):
                dense = activation.numpy()
                operand = csr_matrix(dense.T if form == "csr_b" else dense) if form in ("csr_b", "csr_both") else dense
            with phase(report, "compute"):
                product = operand @ weight if form == "csr_b" else weight @ operand
            with phase(report, "materialize"):
                product = product.toarray() if issparse(product) else product
                if form == "csr_b":
                    product = np.ascontiguousarray(product.T)
            with phase(report, "to_hopper", sync):
                out.copy_(torch.from_numpy(product))
            return out
    else:
        dense_weight = torch.from_numpy(a.T.copy() if form == "csr_b" else a).cuda()
        weight = dense_weight.to_sparse_csr() if form in ("csr_a", "csr_both") else dense_weight
        del dense_weight

        def call(report):
            with phase(report, "packing", sync):
                operand = b_gpu.T.contiguous().to_sparse_csr() if form == "csr_b" else b_gpu.to_sparse_csr() if form == "csr_both" else b_gpu
            with phase(report, "compute", sync):
                if form == "dense":
                    product = torch.mm(weight, operand)
                else:
                    product = torch.sparse.mm(operand, weight) if form == "csr_b" else torch.sparse.mm(weight, operand)
            with phase(report, "materialize", sync):
                if product.layout != torch.strided:
                    product = product.to_dense()
                if form == "csr_b":
                    product = product.T.contiguous()
            return product
    return timed_block(call, sync, d["warmups"], d["samples"], verify)


def worker(values):
    n, da, db, form, device, seed, mode = values
    result = synthetic(int(n), int(da), int(db), form, device, int(seed), design(mode == "smoke"))
    print(json.dumps(result, allow_nan=False), flush=True)


def synthetic_jobs(out, d):
    cases = list(grid(d["smoke"]))
    jobs = []
    for block in range(d["blocks"]):
        order = list(cases)
        random.Random(711 + block // 2).shuffle(order)
        for i, (n, da, db, form) in enumerate(order):
            # The same N/density/seed is shared across formats. Reverse device
            # order every other block, keeping the two measurements adjacent.
            devices = DEVICES if (i + block) % 2 == 0 else DEVICES[::-1]
            for device in devices:
                jobs.append((block, n, da, db, form, device))
    bar = Progress("synthetic", len(jobs))
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(d["threads"])
    for index, (block, n, da, db, form, device) in enumerate(jobs, 1):
        key = f"n{n}_a{da}_b{db}_{form}_{device}_r{block + 1:02}"
        path = out / "synthetic" / (key + ".json")
        if path.is_file():
            bar.show(index, key, False)
            continue
        seed = 711 + block
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(n), str(da), str(db),
               form, device, str(seed), "smoke" if d["smoke"] else "full"]
        started = monotonic()
        process = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
        if process.returncode:
            (out / "synthetic" / "worker_error.log").write_text(f"{key}\n{process.stdout}\n{process.stderr}")
            raise RuntimeError(f"{key} did not pass; see synthetic/worker_error.log")
        result = json.loads(process.stdout.strip().splitlines()[-1])
        write_json(path, {**result, "n": n, "a": da, "b": db, "format": form, "device": device,
                          "block": block, "seed": seed, "worker_wall_s": monotonic() - started})
        bar.show(index, key)


def qwen_utilities():
    sys.path.insert(0, str(QWEN_SOURCE))
    from checkpoint import discover_checkpoint, verify_checkpoint
    from protocol import read_tokens, sha
    from prepare import context_slice
    return discover_checkpoint, verify_checkpoint, read_tokens, sha, context_slice


def prompt_bundle(source, d):
    _, _, read_tokens, sha, crop = qwen_utilities()
    candidates = read_json(source / "index.json")["prompts"]
    random.Random(113).shuffle(candidates)
    entries, contexts = [], set()
    for candidate in candidates:
        h = candidate["context_sha256"]
        if h in contexts:
            continue
        path = source / candidate["tokens_file"]
        if sha(path) != candidate["tokens_sha256"]:
            raise RuntimeError(f"Prompt checksum mismatch: {path}")
        prompt = read_tokens(path)
        lengths = set(d["contexts"]) | {max(d["contexts"])}
        framed = {}
        for n in lengths:
            budget = n - len(prompt["prefix"]) - len(prompt["suffix"])
            framed[str(n)] = prompt["prefix"] + crop(prompt["context"], budget) + prompt["suffix"]
            if len(framed[str(n)]) != n:
                raise RuntimeError("Prompt token count mismatch")
        entries.append({"source_id": candidate["source_id"], "context_sha256": h,
                        "domain": candidate["domain"], "tokens": framed})
        contexts.add(h)
        if len(entries) == d["blocks"] + d["prompts"]:
            return entries
    raise RuntimeError("Not enough independent source contexts in the existing prompt capture")


def model_loader(checkpoint, config):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = dict(config)
    model_type = cfg.pop("model_type")
    print(f"Loading local Qwen: {checkpoint['folder']}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint["folder"], config=AutoConfig.for_model(model_type, **cfg), local_files_only=True,
        dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="flash_attention_3",
        use_safetensors=True,
    ).eval()
    if (model.config._attn_implementation != "flash_attention_3"
            or {str(p.device) for p in model.parameters()} != {"cuda:0"}
            or any(p.dtype != torch.bfloat16 for p in model.parameters() if p.is_floating_point())):
        raise RuntimeError("Expected all-CUDA BF16 Qwen with FlashAttention 3")
    return model


def masked(x, threshold):
    return x.masked_fill(x.float().abs() <= threshold, 0)


def projection(x, mode, w, threshold, report=None):
    import torch
    import torch.nn.functional as F

    sync = torch.cuda.synchronize
    if mode in PATHS[:2]:
        with phase(report, "packing", sync):
            operand = masked(x, threshold) if mode == PATHS[1] else x
        with phase(report, "compute", sync):
            return F.linear(operand, w)
    with phase(report, "packing", sync):
        operand = masked(x, threshold).float().reshape(-1, x.shape[-1]).to_sparse_csr()
    if mode == "hopper_threshold_csr":
        with phase(report, "compute", sync):
            return torch.sparse.mm(operand, w).to(x.dtype).reshape(*x.shape[:-1], w.shape[-1])
    with phase(report, "to_grace", sync):
        values = operand.values().cpu().numpy()
        cols = operand.col_indices().cpu().numpy()
        offsets = operand.crow_indices().cpu().numpy()
    from scipy.sparse import csr_matrix
    with phase(report, "materialize_input"):
        operand_cpu = csr_matrix((values, cols, offsets), shape=tuple(operand.shape), copy=False)
    with phase(report, "compute"):
        result = operand_cpu @ w
    with phase(report, "to_hopper", sync):
        return torch.from_numpy(result).to(device=x.device, dtype=x.dtype).reshape(*x.shape[:-1], w.shape[-1])


def down_projections(model):
    modules = {i: model.model.layers[i].mlp.down_proj for i in LAYERS}
    if any(module.bias is not None or tuple(module.weight.shape) != (5120, 27648) for module in modules.values()):
        raise RuntimeError("Unexpected down_proj layout")
    return modules


def capture(model, tokens, rows):
    import torch

    history, hooks = {}, []
    current = "prefill"

    def record(layer):
        def hook(_module, args):
            x = args[0]
            n = max(rows)
            if current == "prefill":
                start = (x.shape[-2] - n) // 2
                history[layer, current] = x[0, start:start + n].detach().clone()
            else:
                history[layer, current] = x[0].detach().clone()
        return hook

    for i, module in down_projections(model).items():
        hooks.append(module.register_forward_pre_hook(record(i)))
    try:
        ids = torch.tensor([tokens], device="cuda:0")
        outputs = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        current = "decode"
        model(input_ids=outputs.logits[:, -1].argmax(-1, keepdim=True),
              past_key_values=outputs.past_key_values, use_cache=True, logits_to_keep=1)
    finally:
        for hook in hooks:
            hook.remove()
    for i in LAYERS:
        if history[i, "prefill"].shape[0] != max(rows) or history[i, "decode"].shape[0] != 1:
            raise RuntimeError("Replay did not capture the declared number of token rows")
    return history


def fp32_weights(module):
    # CPU storage is created under the outer numactl membind policy.
    return module.weight.detach().T.float().cpu().contiguous().numpy()


def replay(model, prompts, out, d, weights_cpu):
    import torch
    import torch.nn.functional as F

    modules = down_projections(model)
    weights_gpu = {i: torch.from_numpy(weights_cpu[i]).cuda() for i in LAYERS}
    bar = Progress("qwen replay", d["blocks"] * len(LAYERS) * len(d["rows"]) * len(PATHS))
    index = 0
    for block, prompt in enumerate(prompts[:d["blocks"]]):
        pending = []
        for layer in LAYERS:
            for nr in d["rows"]:
                paths = list(PATHS)
                random.Random(887 + block * 13 + layer * 17 + nr).shuffle(paths)
                pending.extend((layer, nr, mode, out / "replay" / f"l{layer}_t{nr}_{mode}_r{block + 1:02}.json")
                               for mode in paths)
        history = capture(model, prompt["tokens"][str(max(d["contexts"]))], d["rows"]) if any(
            not path.exists() for _, _, _, path in pending) else None
        for layer, nr, mode, path in pending:
            index += 1
            if path.exists():
                bar.show(index, path.stem, False)
                continue
            x = history[layer, "decode" if nr == 1 else "prefill"]
            start = (x.shape[0] - nr) // 2
            x = x[start:start + nr]
            base_weight = modules[layer].weight
            weight = weights_cpu[layer] if mode == PATHS[3] else weights_gpu[layer] if mode == PATHS[2] else base_weight
            expected = None

            def verify(result):
                nonlocal expected
                if expected is None:
                    expected = F.linear(x if mode == PATHS[0] else masked(x, d["threshold"]), base_weight)
                validate_output(result, expected)

            result = timed_block(lambda info: projection(x, mode, weight, d["threshold"], info),
                                 torch.cuda.synchronize, d["warmups"], d["samples"], verify)
            fraction = float((x.float().abs() <= d["threshold"]).float().mean())
            write_json(path, {**result, "layer": layer, "rows": nr, "mode": mode, "block": block,
                              "context_sha256": prompt["context_sha256"], "threshold_fraction": fraction})
            bar.show(index, path.stem)
    del weights_gpu
    torch.cuda.empty_cache()


def offloaded(mode):
    return {"grace_layer_1": (1,), "grace_layer_2": (2,), "grace_both": LAYERS}.get(mode, ())


@contextmanager
def route(model, mode, threshold, cpu_bf16, cpu_fp32):
    import torch

    modules = down_projections(model)
    original = {i: m.forward for i, m in modules.items()}
    placed = offloaded(mode)
    decode = False
    gpu_fp32 = {}
    for i, module in modules.items():
        def forward(x, layer=i, base=original[i], target=module):
            if not decode or mode == PATHS[0]:
                return base(x)
            if layer in placed:
                return projection(x, PATHS[3], cpu_fp32[layer], threshold)
            if mode == PATHS[2]:
                return projection(x, PATHS[2], gpu_fp32[layer], threshold)
            return projection(x, PATHS[1], target.weight, threshold)
        module.forward = forward

    def activate():
        nonlocal decode
        decode = True
        if mode == PATHS[2]:
            for i in LAYERS:
                gpu_fp32[i] = torch.from_numpy(cpu_fp32[i]).cuda()
        for i in placed:
            modules[i].weight = torch.nn.Parameter(cpu_bf16[i], requires_grad=False)

    timing = {"activate": activate}
    try:
        yield timing
    finally:
        started = perf_counter_ns()
        gpu_fp32.clear()
        for i, module in modules.items():
            module.forward = original[i]
            if module.weight.device.type == "cpu":
                module.weight = torch.nn.Parameter(cpu_bf16[i].cuda(), requires_grad=False)
        torch.cuda.synchronize()
        timing["restore_s"] = seconds(started)


def generate(model, prompt, mode, d, cpu_bf16, cpu_fp32, teacher=None, score=False):
    import torch

    sync = torch.cuda.synchronize
    ids = torch.tensor([prompt], device="cuda:0")
    cache = None
    tokens, elapsed, losses, predict, finite = [], [], [], [], []
    sync()
    torch.cuda.reset_peak_memory_stats()
    baseline_bytes = torch.cuda.memory_allocated()
    with route(model, mode, d["threshold"], cpu_bf16, cpu_fp32) as transition:
        for step in range(d["tokens"]):
            started = perf_counter_ns()
            outputs = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            logits = outputs.logits[:, -1]
            predicted = logits.argmax(-1, keepdim=True)
            # No .item() or per-step transfer is needed to feed the next CUDA call.
            ids = predicted if teacher is None else teacher[step]
            cache = outputs.past_key_values
            del outputs
            sync()
            elapsed.append(seconds(started))
            tokens.append(ids)
            predict.append(predicted)
            finite.append(torch.isfinite(logits).all())
            if score:
                losses.append(-logits.float().log_softmax(-1).gather(1, ids))
            sync()  # Complete validation/scoring outside the next timed token.
            del logits
            if step == 0:
                prefill_peak = torch.cuda.max_memory_allocated()
                transition_start = perf_counter_ns()
                transition["activate"]()
                sync()
                transition_s = seconds(transition_start)
                transition_peak = torch.cuda.max_memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                decode_start_bytes = torch.cuda.memory_allocated()
        if int(cache.get_seq_length()) != len(prompt) + d["tokens"] - 1:
            raise RuntimeError("Unexpected generation KV length")
        decode_peak = torch.cuda.max_memory_allocated()
        del cache
    request_peak = max(transition_peak, torch.cuda.max_memory_allocated())
    if not torch.stack(finite).all().item():
        raise RuntimeError("Non-finite generation logits")
    predicted_ids = torch.cat(predict, dim=1).flatten().tolist()
    restore = transition["restore_s"]
    payload = {"token_ids": torch.cat(tokens, dim=1).flatten().tolist(), "step_s": elapsed,
               "ttft_s": elapsed[0], "transition_s": transition_s, "restore_s": restore,
               "decode_median_s": sorted(elapsed[1:])[len(elapsed[1:]) // 2],
               "request_s": sum(elapsed) + transition_s + restore,
               "baseline_bytes": baseline_bytes, "decode_start_bytes": decode_start_bytes,
               "prefill_peak_bytes": prefill_peak, "decode_peak_bytes": decode_peak,
               "peak_bytes": request_peak}
    if score:
        loss = torch.cat(losses, dim=1).flatten()
        if not torch.isfinite(loss).all():
            raise RuntimeError("Non-finite teacher-forced loss")
        payload["decode_nll"] = float(loss[1:].mean())
        payload["decode_match"] = sum(a == b for a, b in zip(predicted_ids[1:], payload["token_ids"][1:])) / (d["tokens"] - 1)
    return payload


def interval(values, statistic=None):
    import numpy as np
    x = np.asarray(values, dtype=float)
    if not len(x):
        raise ValueError("Missing measurements")
    statistic = statistic or np.median
    samples = x[np.random.default_rng(961).integers(len(x), size=(4000, len(x)))]
    lo, hi = np.quantile(statistic(samples, axis=1), [0.025, 0.975])
    return [float(statistic(x)), float(lo), float(hi)]


def generation_case(model, prompt, context, mode, path, d, cpu_bf16, cpu_fp32, teacher=None, score=False):
    import torch
    if path.exists():
        return read_json(path), False
    labels = None if teacher is None else torch.tensor(teacher, device="cuda:0").view(-1, 1, 1)
    row = generate(model, prompt["tokens"][str(context)], mode, d, cpu_bf16, cpu_fp32, labels, score)
    row.update(mode=mode, context=context, source_id=prompt["source_id"], context_sha256=prompt["context_sha256"])
    write_json(path, row)
    return row, True


def inference_jobs(model, prompts, out, d, cpu_bf16, cpu_fp32):
    import numpy as np
    cases = [(p, context) for p in prompts[d["blocks"]:] for context in d["contexts"]]
    quality = Progress("qwen quality", 2 * len(cases))
    differences = {n: [] for n in d["contexts"]}
    for i, (prompt, context) in enumerate(cases):
        key = f"p{i // len(d['contexts']):02}_t{context}"
        original, fresh = generation_case(model, prompt, context, PATHS[0],
                                          out / "quality" / f"{key}_{PATHS[0]}.json", d,
                                          cpu_bf16, cpu_fp32, score=True)
        quality.show(2 * i + 1, f"{key} reference", fresh)
        thresholded, fresh = generation_case(model, prompt, context, PATHS[1],
                                             out / "quality" / f"{key}_{PATHS[1]}.json", d,
                                             cpu_bf16, cpu_fp32, teacher=original["token_ids"], score=True)
        quality.show(2 * i + 2, f"{key} threshold", fresh)
        differences[context].append(thresholded["decode_nll"] - original["decode_nll"])
    estimates = {str(context): interval(values, np.mean) for context, values in differences.items()}
    passed = all(estimate[2] <= d["quality_margin"] for estimate in estimates.values())
    write_json(out / "quality_gate.json", {"passed": passed, "smoke_override": d["smoke"],
               "delta_nll_mean_ci95": estimates, "margin": d["quality_margin"],
               "scope": "decode consistency against the unmodified model's greedy continuation, not task accuracy"})
    eligible = MODES if passed or d["smoke"] else PATHS[:1]
    if len(eligible) == 1:
        print("Quality gate rejected: only original Hopper inference will be timed. See quality_gate.json.", flush=True)
    routed = Progress("qwen inference", len(eligible) * len(cases))
    for i, (prompt, context) in enumerate(cases):
        key = f"p{i // len(d['contexts']):02}_t{context}"
        modes = list(eligible)
        random.Random(1559 + i // 2).shuffle(modes)
        if i % 2:
            modes.reverse()
        for j, mode in enumerate(modes):
            _, fresh = generation_case(model, prompt, context, mode,
                                       out / "inference" / f"{key}_{mode}.json", d, cpu_bf16, cpu_fp32)
            routed.show(i * len(modes) + j + 1, f"{key} {mode}", fresh)
    return "complete" if len(eligible) > 1 else "quality_rejected"


def figure_data(out, folder):
    return [read_json(path) for path in sorted((out / folder).glob("*.json"))]


def rows_csv(path, rows):
    if not rows:
        return
    flat = [{k: json.dumps(v, separators=(",", ":")) if isinstance(v, (dict, list)) else v
             for k, v in row.items()} for row in rows]
    keys = list(dict.fromkeys(k for row in flat for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(flat)


def summarize(out, d):
    import numpy as np
    synthetic_data = figure_data(out, "synthetic")
    replay_data = figure_data(out, "replay")
    inference_data = figure_data(out, "inference")
    quality_data = figure_data(out, "quality")
    for name, rows in (("synthetic", synthetic_data), ("replay", replay_data),
                       ("inference", inference_data), ("quality", quality_data)):
        rows_csv(out / f"{name}.csv", rows)
    look = {(r["n"], r["a"], r["b"], r["format"], r["device"], r["block"]): r for r in synthetic_data}
    pairs = []
    for n, da, db, form in grid(d["smoke"]):
        key = (n, da, db, form)
        for regime in ("first", "warm"):
            def metric(r):
                return r["first_s"] if regime == "first" else float(np.median(r["warm_s"]))
            ratios = [metric(look[(*key, "grace", i)]) / metric(look[(*key, "hopper", i)])
                      for i in range(d["blocks"]) if all((*key, k, i) in look for k in DEVICES)]
            if not ratios:
                continue
            val, lo, hi = interval(ratios)
            winner = "incomplete" if len(ratios) != d["blocks"] else "smoke" if d["smoke"] else (
                "grace" if hi <= d["routing_ratio"] else "hopper" if lo >= 1 / d["routing_ratio"] else "uncertain")
            pairs.append({"n": n, "a": da, "b": db, "format": form, "regime": regime,
                          "paired_blocks": len(ratios), "grace_over_hopper": val,
                          "ci95_low": lo, "ci95_high": hi, "winner": winner})
    rows_csv(out / "paired_ratios.csv", pairs)
    replay_pairs = []
    replay_lookup = {(r["layer"], r["rows"], r["mode"], r["block"]): r for r in replay_data}
    for layer in LAYERS:
        for nr in d["rows"]:
            for mode in PATHS[1:]:
                for baseline_mode in (PATHS[0], PATHS[1]) if mode != PATHS[1] else (PATHS[0],):
                    ratios = [float(np.median(replay_lookup[layer, nr, mode, i]["warm_s"])
                                    / np.median(replay_lookup[layer, nr, baseline_mode, i]["warm_s"]))
                              for i in range(d["blocks"]) if all((layer, nr, k, i) in replay_lookup
                                                                 for k in (mode, baseline_mode))]
                    if ratios:
                        estimate, lo, hi = interval(ratios)
                        replay_pairs.append({"layer": layer, "rows": nr, "mode": mode,
                                             "baseline": baseline_mode, "paired_blocks": len(ratios),
                                             "time_ratio": estimate, "ci95_low": lo, "ci95_high": hi})
    rows_csv(out / "replay_paired_ratios.csv", replay_pairs)
    inference_pairs = []
    for context in d["contexts"]:
        matched = {mode: {r["source_id"]: r for r in inference_data
                          if r["context"] == context and r["mode"] == mode} for mode in MODES}
        for mode in MODES[1:]:
            for baseline_mode in (PATHS[0], PATHS[1]) if mode != PATHS[1] else (PATHS[0],):
                base, candidate = matched[baseline_mode], matched[mode]
                keys = sorted(base.keys() & candidate.keys())
                if not keys:
                    continue
                for metric in ("decode_median_s", "request_s"):
                    estimate, lo, hi = interval([candidate[k][metric] / base[k][metric] for k in keys])
                    inference_pairs.append({"context": context, "mode": mode, "baseline": baseline_mode,
                                            "paired_prompts": len(keys), "metric": metric, "time_ratio": estimate,
                                            "ci95_low": lo, "ci95_high": hi})
    rows_csv(out / "inference_paired_ratios.csv", inference_pairs)
    records = {"synthetic_workers": len(synthetic_data), "replay_blocks": len(replay_data),
               "generations": len(inference_data), "quality_passes": len(quality_data)}
    summary = ["# Grace / Hopper sweep", "", f"Mode: {'smoke' if d['smoke'] else 'full'}", ""]
    for k, v in records.items():
        summary.append(f"- {k}: {v}/{counts(d)[k]}")
    gate = out / "quality_gate.json"
    if gate.exists():
        summary += ["", f"- Quality gate: {'PASS' if read_json(gate)['passed'] else 'REJECTED'}",
                    "- Quality uses baseline-continuation NLL; measured comparisons apply to this workload."]
    (out / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return synthetic_data, replay_data, inference_data, quality_data


def plots(out, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    synth, replayed, runs, quality = summarize(out, d)
    target = out / "plots"
    target.mkdir(exist_ok=True)
    colors = {"grace": "#c85e29", "hopper": "#187795"}
    labels = {"hopper_original": "Hopper BF16", "hopper_threshold_dense": "Hopper threshold dense",
              "hopper_threshold_csr": "Hopper threshold CSR", "grace_threshold_csr": "Grace threshold CSR",
              "grace_layer_1": "Grace layer 1", "grace_layer_2": "Grace layer 2", "grace_both": "Grace both"}

    def save(fig, name):
        fig.savefig(target / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    def curve(ax, x, values, label, **kwargs):
        stats = [interval(group) for group in values]
        mid, lo, hi = np.asarray(stats).T
        ax.plot(x, mid, marker="o", label=label, **kwargs)
        ax.fill_between(x, lo, hi, color=kwargs.get("color"), alpha=0.15)

    def warm(row):
        return 1000 * float(np.median(row["warm_s"]))

    if synth:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        for ax, regime in zip(axes, ("First call", "After warmup")):
            for dev in DEVICES:
                selected = [r for r in synth if r["a"] == r["b"] == 100 and r["device"] == dev]
                xs = sorted({r["n"] for r in selected})
                if xs:
                    ys = [[1000 * r["first_s"] if regime == "First call" else warm(r)
                           for r in selected if r["n"] == n] for n in xs]
                    curve(ax, xs, ys, dev.capitalize(), color=colors[dev])
            ax.set(xscale="log", yscale="log", xlabel="Square matrix side N",
                   ylabel="HBM-to-HBM time (ms)", title=regime)
            ax.legend()
        save(fig, "01_size_first_vs_warm")

        ns = sorted({r["n"] for r in synth if min(r["a"], r["b"]) < 100})
        if ns:
            fig, axes = plt.subplots(3, len(ns), figsize=(max(6, 3.2 * len(ns)), 8), squeeze=False, layout="constrained")
            for j, n in enumerate(ns):
                for i, (title, valid) in enumerate((
                    ("A sparse", lambda a, b: a < 100 and b == 100),
                    ("B sparse", lambda a, b: b < 100 and a == 100),
                    ("Both sparse", lambda a, b: a == b < 100),
                )):
                    ax = axes[i, j]
                    for dev in DEVICES:
                        for sparse in (False, True):
                            selected = [r for r in synth if r["n"] == n and r["device"] == dev
                                        and valid(r["a"], r["b"]) and (r["format"] != "dense") == sparse]
                            xs = sorted({100 - min(r["a"], r["b"]) for r in selected})
                            if xs:
                                curve(ax, xs, [[warm(r) for r in selected if 100 - min(r["a"], r["b"]) == x] for x in xs],
                                      f"{dev} {'CSR' if sparse else 'dense'}", color=colors[dev],
                                      linestyle="--" if sparse else "-")
                    ax.set(title=f"{n} · {title}", yscale="log", xlabel="Zeros (%)", ylabel="Warm time (ms)")
                    if i == 0 and j == 0:
                        ax.legend(fontsize=8)
            save(fig, "02_dense_vs_csr")

    if replayed:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        for layer, ax in zip(LAYERS, axes):
            for mode in PATHS:
                selected = [r for r in replayed if r["layer"] == layer and r["mode"] == mode]
                xs = sorted({r["rows"] for r in selected})
                if xs:
                    curve(ax, xs, [[warm(r) for r in selected if r["rows"] == n] for n in xs], labels[mode])
            ax.set(title=f"Layer {layer}", xscale="log", yscale="log", xlabel="Activation rows", ylabel="Warm time (ms)")
            ax.legend(fontsize=8)
        save(fig, "03_qwen_down_proj")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        for nr, ax in zip((1, max(r["rows"] for r in replayed)), axes):
            bottom = np.zeros(len(PATHS))
            for stage in ("packing", "to_grace", "materialize_input", "compute", "to_hopper"):
                ys = [1000 * np.median([r["diagnostic_s"].get(stage, 0) for r in replayed
                                       if r["mode"] == mode and r["rows"] == nr] or [0]) for mode in PATHS]
                ax.bar(range(len(PATHS)), ys, bottom=bottom, label=stage)
                bottom += ys
            ax.set_xticks(range(len(PATHS)), [labels[m] for m in PATHS], rotation=20, ha="right")
            ax.set(title=f"{nr} activation rows", ylabel="Diagnostic stage time (ms)")
        axes[-1].legend(fontsize=8)
        save(fig, "06_stage_breakdown")

    if runs:
        contexts = sorted({r["context"] for r in runs})
        fig, axes = plt.subplots(2, len(contexts), figsize=(6 * len(contexts), 8), squeeze=False, layout="constrained")
        for col, context in enumerate(contexts):
            for i, memory in enumerate(("peak_bytes", "decode_peak_bytes")):
                ax = axes[i, col]
                for mode in MODES:
                    sel = [r for r in runs if r["context"] == context and r["mode"] == mode]
                    if not sel:
                        continue
                    y, lo, hi = interval([1000 * r["decode_median_s"] for r in sel])
                    x = float(np.median([r[memory] for r in sel])) / 2**30
                    ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", label=labels[mode])
                ax.set(title=f"{context} tokens", xlabel=f"{'Request' if i == 0 else 'Decode'} peak HBM (GiB allocated)",
                       ylabel="Decode time per token (ms)")
                ax.legend(fontsize=8)
        save(fig, "04_qwen_latency_vs_hbm")

    if quality:
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for i, context in enumerate(sorted({r["context"] for r in quality})):
            a = {r["source_id"]: r["decode_nll"] for r in quality if r["context"] == context and r["mode"] == PATHS[0]}
            b = {r["source_id"]: r["decode_nll"] for r in quality if r["context"] == context and r["mode"] == PATHS[1]}
            pair = [b[k] - a[k] for k in sorted(a.keys() & b.keys())]
            if pair:
                y, lo, hi = interval(pair, np.mean)
                ax.scatter([i] * len(pair), pair, alpha=0.25)
                ax.errorbar(i, y, yerr=[[y - lo], [hi - y]], fmt="o", color="#183f54")
        contexts = sorted({r["context"] for r in quality})
        ax.set_xticks(range(len(contexts)), [str(n) for n in contexts])
        ax.axhline(d["quality_margin"], linestyle="--", color="#c85e29", label="Predeclared margin")
        ax.axhline(0, color="gray")
        ax.set(xlabel="Input tokens", ylabel="Change in decode NLL (nats/token)")
        ax.legend()
        save(fig, "05_threshold_quality")


def hardware():
    pids = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    )
    if any(line.strip().isdigit() for line in pids.splitlines()):
        raise RuntimeError("GH200 GPU already has an active compute process")
    code = """
from importlib.metadata import version
import json, numpy, scipy, matplotlib, torch, flash_attn_interface
assert torch.cuda.is_available() and 'GH200' in torch.cuda.get_device_name(0), 'GH200 required'
p = torch.cuda.get_device_properties(0)
data = dict(torch=torch.__version__, transformers=version('transformers'),
            flash_attn_3=version('flash-attn-3'), cuda=torch.version.cuda,
            numpy=numpy.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__,
            gpu=p.name, gpu_uuid=str(getattr(p, 'uuid', '')), gpu_bytes=p.total_memory)
expected = dict(torch='2.11.0+cu128', transformers='4.57.1', flash_attn_3='3.0.1')
assert all(data[k] == v for k, v in expected.items()), f'Expected original fa3 environment; found {data}'
print(json.dumps(data))
"""
    info = json.loads(subprocess.check_output([sys.executable, "-c", code], text=True, timeout=60).strip().splitlines()[-1])
    info["numa_policy"] = subprocess.check_output(["numactl", "--show"], text=True, timeout=15)
    if "membind: 0" not in info["numa_policy"] or "cpubind: 0" not in info["numa_policy"]:
        raise RuntimeError("This run requires CPU and memory binding to Grace NUMA node 0")
    info["host"] = os.uname().nodename
    return info


def source_identity():
    from hashlib import sha256
    files = [Path(__file__).resolve(), REPO / "thesis/scripts/run_grace_hopper_sweep_22-11-26.sh", QWEN_SOURCE / "checkpoint.py", QWEN_SOURCE / "prepare.py",
             QWEN_SOURCE / "protocol.py", MATRIX_SOURCE / "worker.py", MATRIX_SOURCE / "grid.py"]
    return {str(p.relative_to(REPO)): sha256(p.read_bytes()).hexdigest() for p in files}


def run(out, d, checkpoint, config, prompts):
    import torch
    torch.set_num_threads(d["threads"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = model_loader(checkpoint, config)
    with torch.inference_mode():
        modules = down_projections(model)
        cpu_bf16 = {i: m.weight.detach().cpu() for i, m in modules.items()}
        cpu_fp32 = {i: fp32_weights(m) for i, m in modules.items()}
        # A small normal prefill/ decode initializes the model before any timed
        # generation. No experiment rows or results come from this calibration.
        capture(model, prompts[0]["tokens"][str(max(d["contexts"]))], (1,))
        torch.cuda.synchronize()
        replay(model, prompts, out, d, cpu_fp32)
        gc.collect()
        torch.cuda.empty_cache()
        return inference_jobs(model, prompts, out, d, cpu_bf16, cpu_fp32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true", help="Print counts only; needs no GPU")
    action.add_argument("--plots-only", type=Path, metavar="RUN_FOLDER")
    action.add_argument("--worker", nargs=7, help=argparse.SUPPRESS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path, metavar="RUN_FOLDER")
    parser.add_argument("--date", help="Default: current Athens date, dd-mm-yy")
    parser.add_argument("--prompts-dir", type=Path,
                        default=OUTPUTS / "qwen_sparsity_full_20261120T065200Z_j5sb85h7_Qwen_MLP_Sparsity/prompts",
                        help="Existing Qwen sparsity prompts/ directory containing index.json")
    parser.add_argument("--model-dir", type=Path, help="Existing local checkpoint directory")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / "models/huggingface")
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.worker)
        return 0
    d = design(args.smoke)
    if args.plan:
        print(json.dumps({"design": d, "counts": counts(d)}, indent=2))
        return 0
    if args.plots_only:
        out = args.plots_only.expanduser().resolve(strict=True)
        plots(out, read_json(out / "manifest.json")["design"])
        return 0
    if args.resume and args.date:
        parser.error("Use --resume without --date")
    if os.environ.get("THESIS_HOST_MALLOC", "0") not in ("", "0"):
        parser.error("Disable the experimental host malloc allocator")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(d["threads"])
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    with (OUTPUTS / ".tma_sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            out = args.resume.expanduser().resolve(strict=True)
            saved = read_json(out / "manifest.json")
            d = saved["design"]
            if args.smoke and not d["smoke"]:
                parser.error("--smoke does not match the saved full run")
            if saved["source"] != source_identity():
                parser.error("Source differs from the recorded implementation; resume with the original code")
            if saved["hardware"] != hardware():
                parser.error("Host, GPU, software or NUMA binding differs from the recorded run")
            checkpoint, config = saved["checkpoint"], saved["model_config"]
            _, verify_checkpoint, _, _, _ = qwen_utilities()
            verify_checkpoint(checkpoint)
            prompts = read_json(out / "prompts.json")
            from hashlib import sha256
            if sha256((out / "prompts.json").read_bytes()).hexdigest() != saved["prompts_sha256"]:
                parser.error("Saved prompt inputs do not match the manifest")
        else:
            date = args.date or datetime.now(ZoneInfo("Europe/Athens")).strftime("%d-%m-%y")
            if not re.fullmatch(r"\d{2}-\d{2}-\d{2}", date):
                parser.error("--date must be dd-mm-yy")
            datetime.strptime(date, "%d-%m-%y")
            prefix = "grace_hopper_sweep_smoke" if d["smoke"] else "grace_hopper_sweep"
            out = OUTPUTS / f"{prefix}_{date}"
            if out.exists():
                parser.error(f"{out} already exists. Use --resume {out} or a different --date.")
            info = hardware()
            discover_checkpoint, _, _, sha, _ = qwen_utilities()
            checkpoint, config = discover_checkpoint(args.cache_dir, args.model_dir)
            prompts = prompt_bundle(args.prompts_dir.expanduser(), d)
            out.mkdir()
            for name in ("synthetic", "replay", "inference", "quality"):
                (out / name).mkdir()
            write_json(out / "prompts.json", prompts)
            write_json(out / "manifest.json", {"design": d, "counts": counts(d), "hardware": info,
                       "checkpoint": checkpoint, "model_config": config, "source": source_identity(),
                       "prompts_sha256": sha(out / "prompts.json"), "prompts_source": str(args.prompts_dir)})
        print(f"Outputs: {out}", flush=True)
        print(json.dumps(counts(d)), flush=True)
        def terminate(_signal, _frame):
            raise KeyboardInterrupt

        previous = signal.signal(signal.SIGTERM, terminate)
        started = monotonic()
        try:
            write_json(out / "status.json", {"status": "running"})
            synthetic_jobs(out, d)
            expected = counts(d)
            gate = out / "quality_gate.json"
            quality_ok = gate.is_file() and read_json(gate)["passed"]
            needed = expected["generations"] if d["smoke"] or quality_ok else d["prompts"] * len(d["contexts"])
            inference_complete = (len(list((out / "inference").glob("*.json"))) == needed
                                  and len(list((out / "replay").glob("*.json"))) == expected["replay_blocks"]
                                  and len(list((out / "quality").glob("*.json"))) == expected["quality_passes"]
                                  and gate.is_file())
            if inference_complete:
                status = "complete" if quality_ok or d["smoke"] else "quality_rejected"
            else:
                status = run(out, d, checkpoint, config, prompts)
            plots(out, d)
            write_json(out / "status.json", {"status": status, "invocation_seconds": monotonic() - started})
        except KeyboardInterrupt:
            write_json(out / "status.json", {"status": "interrupted", "invocation_seconds": monotonic() - started})
            summarize(out, d)
            print(f"Resume with --resume {out}", flush=True)
            return 130
        except Exception as exc:
            write_json(out / "status.json", {"status": "failed", "error": str(exc),
                                            "invocation_seconds": monotonic() - started})
            summarize(out, d)
            raise
        finally:
            signal.signal(signal.SIGTERM, previous)
        print(f"Finished ({status}): {out / 'summary.md'}", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
