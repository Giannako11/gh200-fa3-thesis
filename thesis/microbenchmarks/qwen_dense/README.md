# Dense Qwen decode on grace2

From the repository root on an idle GH200 with the existing fa3 environment,
stock PyTorch build (thesis_host_malloc/manifest.json), local Qwen2.5-32B-Instruct
weights and the committed LongBench-v2 tokens:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate fa3
python thesis/scripts/run_qwen_dense.py --plan
python thesis/scripts/run_qwen_dense.py --smoke
python thesis/scripts/run_qwen_dense.py
```

Override MODEL_DIR (checkpoint), PROMPTS_DIR (directory containing index.json)
or --root (existing thesis_host_malloc directory) if needed. Allow ~2.2 GiB
of temporary storage under that root. The launcher compiles two private libraries.
Only its temporary allocator copy gets a 512 MiB limit. It removes the captures
and binaries when the launcher exits normally.

## Scope

Capture runs Qwen with FA3, BF16 and the existing YaRN4 configuration.
Five distinct contexts are sampled deterministically and cropped to 16K, 32K
and 64K. Prefill uses chunks of up to 8192 tokens. The last real prompt token
is fed separately. Save its post-RoPE Q and all K/V including that token
at layer index 32. The model process exits before replay.

Replay measures one dense single-token attention operation plus the final
reduction with CUDA events. It excludes model execution, allocation, packing,
tensor map setup and validation. This is a layer benchmark, not end-to-end
generation or a dynamic transfer/eviction test. Batch 1, 40 query heads,
8 KV heads, head dimension 128. Each CTA handles 256 consecutive tokens
for one query head in eight steps. Each step reads four 32x32 BF16 tiles
per K and per V. Partial softmax results are merged across the entire context.

1. Run 1 compares regular shared-memory loads, immediate-wait TMA and
   double-buffered TMA on all-HBM and all-Grace KV. The pipeline issues
   the next step before computing the current one. The lowest geometric mean
   of median latency ratios to regular across the six cases wins.
2. Run 2 fixes that kernel and places 0/25/50/75/100% of each KV head's
   tokens in Grace DRAM (suffix), with the rest in HBM (prefix). Every
   token is read directly. There is no sparse selection or CPU prefetch.

Each case uses 10 warmups and 30 timed operations per prompt. Smoke uses
one 4096-token prompt, 2 warmups and 5 timed operations. Replay checks
the final output of each warmup and timed batch against FP32 PyTorch GQA
and verifies Grace page placement before and after timing.

## Results

See `thesis/outputs/after december/qwen_dense_{smoke,full}_UTC/`. Require SUCCESS.
Build, capture and replay output is saved to run.txt. FAILED identifies a failed subprocess.
The device-wide free HBM change during Grace allocation is diagnostic only.
Placement checks use the tensor pointer, live pool bytes and verified NUMA pages.
Raw CSV files include event times, errors, page counts and the observed
HBM allocation delta (may include allocator rounding). Summary CSV files
report logical KV MiB and median and quartiles across prompt medians.
A ratio above 1 means slower than all-HBM for the same kernel.
selection.json records Run 1 scores and the chosen kernel.

Optional diagnostic with Nsight Compute on PATH and profiling permissions:

```bash
python thesis/scripts/run_qwen_dense.py --smoke --profile
```

This profiles the first pipelined attention launch in a separate profile
directory. Inspect pipeline.ncu-rep for instructions and stalls. Never use
profiled times as benchmark results. Issuing async instructions alone does
not establish how much latency is hidden.
