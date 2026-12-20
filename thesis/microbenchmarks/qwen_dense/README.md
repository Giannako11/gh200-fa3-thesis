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

1. Run 1 compares regular loads, serial TMA, double-buffered TMA and
   split K/V TMA on all-HBM and all-Grace KV (3600 timed operations).
   The lowest geometric mean of median latency ratios to regular across
   the six cases wins.
2. Run 2 fixes that kernel and places 0/25/50/75/100% of each KV head's
   tokens in Grace DRAM (suffix), with the rest in HBM (prefix). Every
   token is read directly. There is no sparse selection or CPU prefetch.

Each case uses 10 warmups and 30 timed operations per prompt. Smoke uses
one 4096-token prompt, 2 warmups and 5 timed operations. Replay checks
the final output of each warmup and timed batch against FP32 PyTorch GQA
and verifies Grace page placement before and after timing. The output
must also match exactly across placements for each prompt and kernel.
Smoke checks all four kernels on mixed placements, even if they lose
Run 1. Only the winner contributes timed Run 2 rows (2250 in a full run).

## Split K/V TMA

The double-buffered kernel reserves two 16 KiB K/V stages. The new
`tma_split_16k` reserves one 8 KiB K buffer and one 8 KiB V buffer.
The 16 KiB refers to tile data. Barriers and softmax scratch use additional
shared memory, included in resources.csv. Both kernels use 32x32 BF16 tiles.

1. An elected lane in warp 1 starts K0. Each step it issues the current V
   and waits for K. The block can compute QK while V is in flight.
2. Once all K reads finish, a proxy fence and block synchronization protect
   reuse of the K buffer. Warp 1 starts the next K, if any, and waits for V
   while warp 0 computes the softmax weights.
3. After synchronization all warps accumulate the weighted V. The final
   fence and block synchronization release V for the next step.

Use `split_vs_serial.csv` for the six paired comparisons against tma_serial.
Negative median latency change favors the split kernel. Check the win count
out of five prompts and compare theoretical occupancy in resources.csv.

## Results

See `thesis/outputs/after december/qwen_dense_{smoke,full}_UTC/`. Require SUCCESS.
Build, capture and replay output is saved to run.txt. FAILED identifies a failed subprocess.
The device-wide free HBM change during Grace allocation is diagnostic only.
Placement checks use the tensor pointer, live pool bytes and verified NUMA pages.
Raw CSV columns kv_hbm_bytes and kv_grace_bytes record the actual tensor sizes.
The free-memory delta hbm_delta_bytes can differ due to allocator reuse,
rounding or unrelated device activity. Summary CSV files
report logical KV MiB and median and quartiles across prompt medians.
A ratio above 1 means slower than all-HBM for the same kernel.
selection.json records Run 1 scores and the chosen kernel.

## Check the TMA pipeline separately

The original Run 1 at commit 8524ae8 used thread 0 to issue TMA copies
and waited for step 0 before issuing step 1. This allowed overlap from
step 1 onward. With CUDA 13.0.88 targeting sm_90a, nvdisasm showed
ELECT and a conditional back edge around each TMA instruction.
The v2 kernels elect one issuer in warp 0 once per block. The v2
pipeline also starts both stages before the first wait. See the NVIDIA
[async copy guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)
for thread election and multi-stage prefetching.

```bash
python thesis/scripts/run_qwen_dense.py --tma-audit --smoke
python thesis/scripts/run_qwen_dense.py --tma-audit
```

This runs only Run 1 with all eight modes on the same captured inputs.
The full audit uses 7200 timed operations and writes to qwen_dense_audit_full_*.
Use the paired comparisons in audit.csv. A negative percentage means the
candidate took less time. Each pair uses the same prompt and placement.

| Comparison | What changes |
|---|---|
| serial_v1_padded vs serial_v1 | Same serial binary with enough unused dynamic shared memory to match pipeline_v1 |
| pipeline_v1 vs serial_v1_padded | Original pipeline vs serial at equal shared bytes |
| tma_serial vs serial_v1 | Issuer election only |
| pipeline_elect vs pipeline_v1 | Issuer election only |
| tma_pipeline vs pipeline_elect | Early submission of both stages and refill order |
| tma_pipeline vs tma_serial | Revised pipeline vs revised serial |

Check resources.csv for registers, shared bytes and the CUDA occupancy
API's theoretical resident block limit. If padding alone slows the original
serial kernel, the larger reservation carries a cost. A faster pipeline than
padded serial suggests that prefetching recovers some of that cost.
This comparison does not measure overlap directly. Shared memory can affect
the L1 carveout as well as occupancy.

For achieved occupancy and stalls, optionally run the following command
with Nsight Compute and hardware counter permissions. It profiles one
32K prompt, both placements and one post-warmup attention launch per mode.
Use the launch order in run.txt to distinguish the two serial launches
with the same kernel name. The padded launch uses extra dynamic memory.

```bash
python thesis/scripts/run_qwen_dense.py --tma-audit --profile
```

For a quick check of the first split K/V kernel at 4K:

```bash
python thesis/scripts/run_qwen_dense.py --smoke --profile
```

This profiles the first split attention launch in a separate profile
directory. Profiling skips Run 2. Inspect pipeline.ncu-rep for stalls. Never use
profiled times as benchmark results. Issuing async instructions alone does
not establish how much latency is hidden.
