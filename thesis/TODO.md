# this is my todo file where i keep track of some things so i dont forget anything

## 19.11.26 — Qwen activation sparsity distributions — `in progress`

- Prepared 300 real LongBench-v2 questions × 1K/2K/4K/8K/16K/32K/64K:
  2,100 generations, up to 64 new tokens each, using the existing BF16/FA3 model.
- Read-only MLP/Q/K/V sampling, exact-zero/near-zero/block statistics, static
  weight scan, prompt-balanced distributions and source-cluster bootstrap intervals.
- Atomic per-generation checkpoints, retained partial attempts, original-code
  snapshots and resume; diagnostics do not change allocation or numerical values.
- Pending: GH200 smoke, full capture and review of coverage/OOMs/distributions.
  Then replay representative real shapes/values on Grace and Hopper before
  making a placement policy. No automatic routing is claimed by this profiler.
- [Run and resume instructions](qwen_sparsity/README.md).

## 14.10.26 -- setup qwen etc ----- done!

## 01.11.26 — Next steps

1. Benchmark regular GPU loads against TMA with increasing input sizes. ----- `completed*` (06.11.26)
   Compare the times, find where each approach works better and profile the
   main differences. Keep total input size separate from tile size and check
   the effect of caches. Fix the `mbind` argument before the new runs.

   Completed: full controlled sweep, corrected per-range host binding and
   CPU page placement checks, independent allocations, repeated samples,
   separate GPU-evicted/self-primed protocols, plots and targeted profiling.
   The controlled sweep passed 3,480/3,480 workers and 313,200/313,200 samples.

   `*` Follow-up paused: the two timing clusters around 99/125 us for host TMA
   at 32 MiB remain unexplained. The 12/12 targeted profiles passed and show
   different GPU HBM traffic between protocols, but the collected counters
   do not isolate Grace-Hopper C2C traffic or input reads from output writes.
   Remaining work: identify the cause with targeted system-memory/C2C counters
   and timing observations with lower profiler overhead. Keep the original
   unprofiled sweep as the timing reference; profiler CUDA-event times are
   heavily perturbed. This does not block starting step 2; no further full
   sweep is currently scheduled.

2. Verify that PyTorch CUDA tensors can use Grace DRAM via system `malloc`
   and still execute ordinary GPU operations. ----- `completed` (07.11.26)

   Built stock and patched PyTorch from the same pinned source in separate
   prefixes outside the repository. The patched native CUDACachingAllocator
   uses the original CUDA path by default. The runner sets
   `THESIS_HOST_MALLOC=1` only for its host-test subprocesses.

   GH200 validation passed 16/16 checks on one GPU in eager mode. A 32 MiB
   allocation increased HBM use by 32 MiB in stock and patched OFF. With
   the flag ON, cached and uncached tests showed no increase in HBM use
   and confirmed all 512 pages on CPU NUMA node 0. GPU operations on the
   host-backed tensor returned correct results. Stream lifetime, release,
   and bounded OOM recovery also passed.

   See [GH200 results](outputs/torch_host_malloc_20261107T171406Z_o7jc7yft_B_host_malloc/summary.md)
   and [implementation notes](pytorch_host_malloc/README.md).

3. Add a custom allocator for selected CUDA tensors in PyTorch. ----- `completed` (15.11.26)

   Added Grace DRAM allocation and free callbacks and a scoped `MemPool`
   for selected tensors in stock PyTorch 2.11. The GH200 run passed: CUDA
   tensors in Hopper HBM and Grace DRAM coexisted in the same process.
   The 32 MiB Grace tensor added no HBM usage and all 512 pages stayed on
   CPU NUMA node 0. The mixed-memory GPU operation returned correct results.
   Pool teardown invoked the custom free callback and returned live bytes to zero.

   See [step 3 instructions](pytorch_custom_alloc/README.md) and
   [GH200 results](outputs/torch_custom_alloc_20261115T182058Z_qduryofk_C_custom_alloc/result.json).

   Follow-up — block-sparse decode placement: `completed` (15.11.26).
   The benchmark compares the same direct-read CUDA attention path with K/V
   in Hopper HBM and Grace DRAM. It records K/V HBM usage and timed samples
   for both placements, and plots latency by fraction of blocks read.
   [Run instructions](microbenchmarks/sparse_attention_placement/README.md).

   The full run passed 240/240 samples and verified a 32 MiB HBM saving,
   with 2.82–5.24× higher decode latency for all-Grace K/V in this workload.
   [Results](outputs/sparse_attention_placement_20261115T185926Z_36wtnrid_Sparse_KV/summary.md).

   Mixed K/V placement: `completed` (16.11.26). Both the smoke and full runs
   passed on GH200. The full run recorded 280/280 samples across seven layouts,
   reading the same 64 of 128 blocks from a 64 MiB K/V cache.
   With the same 32 MiB HBM saving, median decode time was 28.24, 94.34 and
   138.86 µs when 0, 32 and 64 active blocks were read from Grace, respectively.
   [Full results](outputs/sparse_attention_mixed_20261115T220837Z_va6lhsqu_Sparse_Mixed_KV/summary.md).
