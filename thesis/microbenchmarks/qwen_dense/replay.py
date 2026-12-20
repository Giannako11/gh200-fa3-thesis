"""Replay a dense, single-token GQA layer. No model or synthetic inputs in this process."""
import csv
import ctypes as c
import gc
import json
import math
import os
from pathlib import Path
import random
from statistics import median, quantiles
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pytorch_custom_alloc"))
from grace_pool import GracePool

out, work = map(Path, sys.argv[1:])
plan = json.loads((out / "plan.json").read_text())
torch.backends.cuda.matmul.allow_tf32 = False
torch.cuda.set_device(0)
if torch.cuda.get_device_capability() != (9, 0):
    raise RuntimeError("Expected Hopper")
lib = c.CDLL(str(work / "dense.so"))
P, I = c.c_void_p, c.c_int
lib.bench.argtypes = [I, P, P, P, I, I, P, P, P, I, c.POINTER(c.c_float)]
lib.bench.restype = c.c_char_p
rng = random.Random(113)
names = plan["kernels"]
# IDs are the ABI of dense.cu. A mode's position in a plan is NOT its launch ID.
CUDA_ID = {"regular": 0, "tma_serial": 1, "tma_pipeline": 2, "serial_v1": 3,
           "pipeline_v1": 4, "serial_v1_padded": 5, "pipeline_elect": 6,
           "tma_split_16k": 7}
lib.describe.argtypes = [I, c.POINTER(I)]
lib.describe.restype = c.c_char_p


def save_resources():
    props = torch.cuda.get_device_properties(0)
    with (out / "resources.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kernel", "registers_per_thread", "static_shared_bytes",
                         "dynamic_shared_bytes", "max_blocks_per_sm", "theoretical_occupancy_pct"])
        for mode, name in enumerate(names):
            vals = (I * 4)()
            error = lib.describe(CUDA_ID[name], vals)
            if error:
                raise RuntimeError(error.decode())
            occupancy = 100 * vals[3] * 128 / props.max_threads_per_multi_processor
            writer.writerow([name, *vals, occupancy])
            print(name, "max blocks/SM", vals[3], "theoretical occupancy", occupancy, "%")


def reference(q, kv):
    k, v = kv.cuda().float().unbind()
    logits = torch.bmm(q.float().view(8, 5, 128), k.transpose(1, 2)) / math.sqrt(128)
    return torch.bmm(logits.softmax(-1), v).view(40, 128)


def measure(q, kv, ref, pct, modes, pool, checked, validate_all=False):
    n = kv.shape[2]
    ng = n * pct // 100
    nh = n - ng
    if not 0 <= pct <= 100 or ng*100 != n*pct or ng%256 or nh%256:
        raise ValueError(f"Unaligned placement: {ng}/{n} Grace tokens")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before = torch.cuda.mem_get_info()[0]
    h = kv[:, :, :nh].contiguous().cuda() if nh else None
    after_hbm = torch.cuda.mem_get_info()[0]
    hbm_delta = before - after_hbm
    if nh and not pool.is_hbm(h):
        raise RuntimeError("Invalid HBM pointer")
    g = None
    pages = grace_delta = 0
    if ng:
        g = pool.empty_on_grace((2, 8, ng, 128), dtype=torch.bfloat16)
        # mem_get_info reports device-wide free bytes, not this tensor's residency.
        grace_delta = after_hbm - torch.cuda.mem_get_info()[0]
        if grace_delta:
            print(f"Device-wide HBM delta during Grace allocation: {grace_delta} bytes", flush=True)
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = pool.verified_pages(g)
        if (pages <= 0 or pages * page_size != g.nbytes or pool.is_hbm(g)
                or pool.live_bytes() < g.nbytes):
            raise RuntimeError(f"Invalid Grace placement: {pages} pages for {g.nbytes} bytes")
        # Write via a CUDA kernel to ATS memory, outside timing.
        torch.mul(kv[:, :, nh:].contiguous().cuda(), 1, out=g)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if pool.verified_pages(g) != pages:
            raise RuntimeError("Grace placement changed during packing")
    payload = (h.nbytes if nh else 0, g.nbytes if ng else 0)
    if (payload != (nh * 4096, ng * 4096) or sum(payload) != kv.nbytes
            or any(t is not None and not t.is_contiguous() for t in (h, g))):
        raise RuntimeError("Incorrect packed K/V layout or size")
    tmp = torch.empty((40, n//256, 130), device="cuda", dtype=torch.float32)
    result = torch.empty_like(ref, memory_format=torch.contiguous_format)
    args = (q.data_ptr(), h.data_ptr() if nh else None, g.data_ptr() if ng else None,
            nh, ng, tmp.data_ptr(), result.data_ptr(), torch.cuda.current_stream().cuda_stream)
    def execute(mode, count):
        times = (c.c_float * count)()
        error = lib.bench(CUDA_ID[names[mode]], *args, count, times)
        if error:
            raise RuntimeError(error.decode())
        # All comparisons happen after the CUDA end event. Each mode must
        # preserve the same result across repetitions and memory locations.
        torch.testing.assert_close(result, ref, atol=2e-4, rtol=2e-3)
        observed = result.cpu()
        if not torch.equal(checked.setdefault(mode, observed), observed):
            raise RuntimeError(f"Output changed for {names[mode]}, Grace={pct}%")
        return list(times)

    data = {}
    for mode in modes:
        execute(mode, plan["warmup"])
        if plan["audit"] and plan["profile"]:
            # Exactly one post-warmup attention launch per mode and placement.
            # The ncu kernel-name filter excludes merge and the reference checks.
            with torch.cuda.nvtx.range("qwen_audit"):
                times = execute(mode, 1)
        else:
            times = execute(mode, plan["iterations"])
        if not all(math.isfinite(x) and x > 0 for x in times):
            raise RuntimeError("Invalid CUDA timing")
        data[mode] = (times, (result-ref).abs().max().item(), pages, hbm_delta, grace_delta, *payload)
    # The smoke winner need not be the full-run winner. Validate every possible
    # Run 2 path once, outside recorded samples, on the same captured data.
    if validate_all:
        for mode in range(len(names)):
            if mode not in modes:
                execute(mode, 1)
    if ng and pool.verified_pages(g) != pages:
        raise RuntimeError("Grace page count changed")
    return data


def run(number, kernels, placements):
    groups = {}
    with (out / f"run{number}_raw.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tokens","prompt","grace_pct","kernel","iteration","ms","max_abs_error",
                         "grace_pages","hbm_delta_bytes","device_hbm_delta_during_grace_alloc_bytes",
                         "kv_hbm_bytes","kv_grace_bytes"])
        for n in plan["lengths"]:
            for i in range(plan["prompts"]):
                q, kv = torch.load(work / f"{n}-{i}.pt", map_location="cpu", weights_only=True)
                if (q.shape != (40,128) or kv.shape != (2,8,n,128)
                        or any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (q,kv))):
                    raise RuntimeError("Invalid capture")
                q = q.cuda()
                ref = reference(q, kv)
                checked = {}
                for pct in rng.sample(placements, len(placements)):
                    print(f"Run {number}: tokens={n} prompt={i} Grace={pct}%", flush=True)
                    pool = GracePool(work / "grace.so")
                    data = measure(q, kv, ref, pct, rng.sample(kernels, len(kernels)), pool,
                                   checked, validate_all=(number==2 and plan["smoke"]))
                    torch.cuda.synchronize()
                    gc.collect()
                    pool.close()
                    torch.cuda.empty_cache()
                    if pool.live_bytes():
                        raise RuntimeError("Grace allocation leak")
                    for mode, (times, err, pages, delta, grace_delta, hb, gb) in data.items():
                        groups.setdefault((n,pct,mode), []).append(median(times))
                        for j, ms in enumerate(times):
                            writer.writerow([n,i,pct,names[mode],j,ms,err,pages,delta,grace_delta,hb,gb])
                        print(number,n,i,pct,names[mode],round(median(times),5),"ms",flush=True)
                    f.flush()
    with (out / f"run{number}_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tokens","grace_pct","kernel","kv_grace_MiB","kv_hbm_MiB",
                         "median_ms","q1_ms","q3_ms","ratio_vs_same_kernel_hbm"])
        for (n,pct,m), values in sorted(groups.items()):
            q1, mid, q3 = quantiles(values, method="inclusive") if len(values)>1 else values*3
            writer.writerow([n,pct,names[m],n*pct/25600,n*(100-pct)/25600,
                             mid,q1,q3,mid/median(groups[n,0,m])])
    return groups


def comparison_report(groups, filename, checks):
    # Ratios of paired medians avoid comparing unrelated prompts.
    with (out / filename).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tokens", "grace_pct", "comparison", "candidate", "baseline",
                         "median_paired_latency_change_pct", "candidate_wins", "pairs"])
        for n in plan["lengths"]:
            for pct in (0,100):
                for label, candidate, baseline in checks:
                    a = groups[n,pct,names.index(candidate)]
                    b = groups[n,pct,names.index(baseline)]
                    if len(a) != plan["prompts"] or len(b) != len(a):
                        raise RuntimeError("Incomplete comparison")
                    changes = [100*(x/y-1) for x,y in zip(a,b)]
                    delta = median(changes)
                    wins = sum(c<0 for c in changes)
                    writer.writerow([n,pct,label,candidate,baseline,delta,wins,len(changes)])
                    if label=="split_vs_serial":
                        print(f"{n} tokens, Grace {pct}%: split vs serial {delta:+.2f}% latency,"
                              f" split wins {wins}/{len(changes)}", flush=True)


def audit_report(groups):
    checks = [
        ("v1_pipeline_vs_serial", "pipeline_v1", "serial_v1"),
        ("padding_only", "serial_v1_padded", "serial_v1"),
        ("v1_at_equal_shared_bytes", "pipeline_v1", "serial_v1_padded"),
        ("serial_election_only", "tma_serial", "serial_v1"),
        ("pipeline_election_only", "pipeline_elect", "pipeline_v1"),
        ("priming_after_election", "tma_pipeline", "pipeline_elect"),
        ("pipeline_v2_vs_v1", "tma_pipeline", "pipeline_v1"),
        ("v2_pipeline_vs_serial", "tma_pipeline", "tma_serial"),
    ]
    comparison_report(groups, "audit.csv", checks)


save_resources()
first = run(1, list(range(len(names))), [0,100])
if plan["profile"]:
    sys.exit(0)  # Profiled times must never select the Run 2 kernel.
comparison_report(first, "split_vs_serial.csv",
                  [("split_vs_serial", "tma_split_16k", "tma_serial")])
if plan["audit"]:
    audit_report(first)
    sys.exit(0)
# Equal weight to each length and placement, independent of absolute latency.
scores = {name: math.exp(sum(math.log(median(first[n,p,m])/median(first[n,p,0]))
                             for n in plan["lengths"] for p in (0,100))/(2*len(plan["lengths"])))
          for m,name in enumerate(names)}
winner = min(scores, key=scores.get)
print("Run 2 kernel:", winner)
(out / "selection.json").write_text(json.dumps(dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                                                    scores=scores, winner=winner), indent=2))
run(2, [names.index(winner)], plan["placement"])
(out / "SUCCESS").write_text(winner + "\n")
