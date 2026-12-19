# Ampere / SM80 / combination / algorithms

已学习 0 / 10

- [ ] [Hoist reusable work across kernels](loop_fission.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.loop_fission -->
  - Precompute a term independent of the output index in a first kernel, then reuse it from many outputs in a second kernel.
  - 先修 [cosf](../../cuda/numeric/cosf.cu), [thread_private](../../cuda/memory/thread_private.cu), [device_synchronize](../../cuda/runtime/device_synchronize.cu)
- [ ] [Scatter versus gather](scatter_gather.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.scatter_gather -->
  - Input-centric scatter uses atomics for overlapping outputs; output-centric gather accumulates privately. Both compute the same weighted neighborhood.
  - 先修 [atomic_add](../../cuda/memory/atomic_add.cu), [convolution_direct](../image/convolution_direct.cu)
- [ ] [Cutoff neighborhood binning](cutoff_binning.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.cutoff_binning -->
  - Sorted spatial bins make only nearby candidate points available to a gather; an explicit cutoff matches brute-force output.
  - 先修 [scatter_gather](scatter_gather.cu), [spmv_csr](../sparse/spmv_csr.cu)
- [ ] [Four-way spatial partition](quadrant_partition.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.quadrant_partition -->
  - A block counts points in four quadrants, scans counts into offsets, then atomically scatters points into disjoint contiguous child ranges.
  - 先修 [histogram_private](../histogram/histogram_private.cu), [scan_exclusive](../scan/scan_exclusive.cu), [float2_vector](../../cuda/numeric/float2_vector.cu), [scatter_gather](scatter_gather.cu)
- [ ] [Atomic expert-local routing](expert_row_route.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.expert_row_route -->
  - Each token receives a unique position in a contiguous expert range while reverse indices enable a later gather.
  - 先修 [expert_prefix_offsets](../scan/expert_prefix_offsets.cu), [atomic_add](../../cuda/memory/atomic_add.cu)
- [ ] [Locate an expert by cumulative row offsets](expert_group_lookup.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.expert_group_lookup -->
  - Upper-bound lookup handles empty experts and maps compact row indices into padded group storage.
  - 先修 [expert_prefix_offsets](../scan/expert_prefix_offsets.cu)
- [ ] [Weighted MoE output reduction](moe_weighted_gather.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.moe_weighted_gather -->
  - Gather expert responses using reverse route indices, weight top-k contributions and sum per token.
  - 先修 [expert_row_route](expert_row_route.cu)
- [ ] [Greedy decode tile load balancing](greedy_tile_schedule.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.greedy_tile_schedule -->
  - Largest-first assignment selects the least-loaded worker while recording exact coverage of all tasks.
  - 先修 [attention_tile_schedule](../matrix/attention_tile_schedule.cu)
- [ ] [Absolute-position sparse attention budget](stem_prompt_budget.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.stem_prompt_budget -->
  - A schedule based on the full prompt length and an absolute query offset gives the same budget to a position regardless of chunking.
  - 先修 [stem_sparse_mask](../matrix/stem_sparse_mask.cu)
- [ ] [Cooperative count and route](cooperative_expert_route.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.cooperative_expert_route -->
  - CTAs publish shared expert histograms, grid-sync, and emit unique grouped positions in one cooperative kernel.
  - 先修 [cooperative_grid](../../cuda/synchronization/cooperative_grid.cu), [expert_row_route](expert_row_route.cu)
