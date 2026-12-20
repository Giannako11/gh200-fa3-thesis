"""Capture actual post-RoPE Q and cached K/V in the existing fa3 environment."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import torch
from transformers.models.qwen2 import modeling_qwen2 as qwen

thesis = Path(__file__).resolve().parents[2]
sweep = runpy.run_path(str(thesis / "grace_hopper_sweep_22-11-26/sweep_22-11-26.py"))
out, scratch = map(Path, sys.argv[1:])
plan = json.loads((out / "plan.json").read_text())
base = thesis / "outputs" / "qwen_sparsity_full_20261120T065200Z_j5sb85h7"
source = Path(os.getenv("PROMPTS_DIR", str(base) + "_Qwen_MLP_Sparsity/prompts"))
if not source.exists() and "PROMPTS_DIR" not in os.environ:
    source = base / "prompts"
discover = sweep["qwen_utilities"]()[0]
checkpoint, config = discover(Path.home() / "models/huggingface",
                              Path(os.environ["MODEL_DIR"]) if "MODEL_DIR" in os.environ else None)
prompts = sweep["prompt_bundle"](source, dict(contexts=plan["lengths"], blocks=0,
                                             prompts=plan["prompts"]))
model = sweep["model_loader"](checkpoint, config)
layer = plan["layer"]
attn = model.model.layers[layer].self_attn


@torch.inference_mode()
def capture(ids, path):
    n = len(ids)
    tokens = torch.tensor([ids], device="cuda")
    cache = None
    for start in range(0, n-1, 8192):
        chunk = tokens[:, start:min(start+8192, n-1)]
        cache = model(input_ids=chunk, past_key_values=cache, use_cache=True,
                      logits_to_keep=1).past_key_values

    # Last real token is teacher-forced. Observe Q after RoPE only in the target layer.
    observed = []
    original = qwen.apply_rotary_pos_emb

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        observed.append(result[0].detach())
        return result

    def enter(*_):
        qwen.apply_rotary_pos_emb = observe

    def leave(*_):
        qwen.apply_rotary_pos_emb = original

    before = attn.register_forward_pre_hook(enter)
    after = attn.register_forward_hook(leave)
    try:
        cache = model(input_ids=tokens[:, -1:], past_key_values=cache,
                      use_cache=True, logits_to_keep=1).past_key_values
    finally:
        leave()
        before.remove()
        after.remove()
    if hasattr(cache, "layers"):
        k, v = cache.layers[layer].keys, cache.layers[layer].values
    else:
        k, v = cache[layer]
    if (len(observed) != 1 or observed[0].shape != (1, 40, 1, 128)
            or k.shape != (1, 8, n, 128) or v.shape != k.shape
            or any(t.dtype != torch.bfloat16 for t in (observed[0], k, v))):
        raise RuntimeError("Unexpected Qwen GQA, cache layout or dtype")
    torch.save((observed[0][0, :, 0].contiguous().cpu(),
                torch.stack((k[0], v[0])).cpu()), path)


records = []
for n in plan["lengths"]:
    for i, prompt in enumerate(prompts):
        ids = prompt["tokens"][str(n)]
        print("Capturing", n, i, flush=True)
        capture(ids, scratch / f"{n}-{i}.pt")
        records.append(dict(n=n, prompt=i, source_id=prompt["source_id"],
                            sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
sweep["write_json"](out / "capture.json", dict(checkpoint=checkpoint, config=config,
                                               torch=torch.__version__, inputs=records))
