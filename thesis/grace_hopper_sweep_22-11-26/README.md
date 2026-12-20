# Grace / Hopper sweep, 22-11-26

Use the original `fa3` environment on an idle grace2. The launcher binds CPU
and memory to node 0 and uses the existing Qwen2.5-32B checkpoint and the
prompt captures from the previous Qwen sparsity run. No model download,
package installation, or change to the stock PyTorch allocator is performed.

```bash
bash thesis/scripts/run_grace_hopper_sweep_22-11-26.sh --plan
bash thesis/scripts/run_grace_hopper_sweep_22-11-26.sh --smoke &&
bash thesis/scripts/run_grace_hopper_sweep_22-11-26.sh
```

Outputs are `thesis/outputs/grace_hopper_sweep_DD-MM-YY` (Athens date), or
`grace_hopper_sweep_smoke_DD-MM-YY` for smoke. The launcher refuses to overwrite
a same-day run. Use `--date DD-MM-YY` for an explicit date or resume the
existing output by passing its exact path:

```bash
bash thesis/scripts/run_grace_hopper_sweep_22-11-26.sh --resume thesis/outputs/grace_hopper_sweep_DD-MM-YY
bash thesis/scripts/run_grace_hopper_sweep_22-11-26.sh --plots-only thesis/outputs/grace_hopper_sweep_22-11-26_Grace_Hopper_Qwen_Offload
```

Replace DD-MM-YY with the run date. The completed 22 November run was renamed after recording. Its original source is available at commit b8cb064d for exact-source resume checks.

`--model-dir` and `--prompts-dir` override local discovery on a new run.
The manifest checks the checkpoint, prompts, software, machine and source
on resume. Completed blocks or generations are saved atomically and skipped.
A failed worker stops the run, records a failure, and does not write a
successful row. Resume retries that block. Plots-only works without a GPU.
The progress bar shows stage completion and estimates remaining stage time
from the recorded work so far.

## What the numbers mean

- **Synthetic**: 92 shape/format configurations, two devices, 20 paired
  blocks. Same data across devices and formats within a block. Each worker
  records its first operation after data placement, five warmups, and ten
  steady samples. End-to-end time starts with B in HBM and ends with C
  ready in HBM. The full FP32 integer-reference result is checked after
  the first and last measurements. Setup and reference checking are not timed.
  Each dense baseline is FP32 without TF32 on both devices. The first-call
  number does not include process or CUDA-context startup.
- **Qwen replay**: Two layers, four row counts, four paths and 20 distinct
  source contexts. One row comes from a real decode step; 32/256/1024 rows
  come from the center of the real prefill activation. The first replay
  sample is first in its block with the model resident, rather than a cold
  CUDA process. CSR uses FP32 computation on both devices, with BF16
  activations (threshold applied in FP32) and BF16 output. Grace packs in
  Hopper HBM, copies CSR arrays to the CPU, computes with SciPy, and copies
  the result back. The ordinary Hopper reference uses the actual BF16
  linear projection. Synthetic and replay stage attribution comes from
  the first warmup, which deliberately synchronizes at diagnostic
  boundaries. The main timed samples only synchronize at the beginning
  and end of the path, apart from dependencies inherent in CPU copies.
- **Inference**: 24 distinct source contexts, disjoint from replay, each
  tested at 1K and 8K. All variants use ordinary Hopper prefill. The
  candidate offloads apply during decode. A selected layer's BF16 weight
  is released from HBM at the prefill/decode transition and restored after
  the request. Transition and restoration times appear separately and in
  total request time. Report request and decode peak **allocated** HBM,
  not reserved allocator capacity. Each generation uses 32 fixed greedy
  steps, even after an EOS token, so timing compares equal work. The first
  token is from prefill, so each generation contains 31 decode steps.
- **Quality gate**: At threshold 0.001, compare teacher-forced NLL against
  the original model's fixed greedy continuation. This measures agreement
  with the original model on the sampled prompts, not LongBench answer
  accuracy. At each length require the upper endpoint of the two-sided
  bootstrap 95% interval for the mean paired NLL increase to be at most
  0.05 nats/token. A rejection skips the five changed inference variants.
  Smoke exercises the routes regardless of the small smoke quality sample
  and must not be used to make routing claims.
- **Interpretation**: Synthetic Grace/Hopper ratios pair independent
  process runs. A Grace win requires the upper paired bootstrap endpoint
  to be at most 0.90. Hopper uses the reciprocal cutoff; intermediate
  cases are uncertain. Confidence intervals are pointwise, not simultaneous
  coverage over the entire sweep. The existing timing estimate is about
  3–5 hours; the GPU smoke and observed ETA can refine it.

Planned main counts: 58,880 synthetic calls, 10,240 replay calls (47,520
timed calls across both), up to 288 generations, and 96 quality passes.
Calibration and numerical reference work are excluded from those counts.
Results include raw CSV/JSON, a summary, and six figures. If the quality
gate rejects the threshold, the inference plot contains the ordinary
Hopper baseline and the report shows the skipped configurations.
