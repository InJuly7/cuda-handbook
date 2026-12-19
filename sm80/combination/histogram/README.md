# Ampere / SM80 / combination / histogram

已学习 0 / 4

- [ ] [histogram global](histogram_global.cu) - `sm_80`  <!-- lesson: sm80.combination.histogram.histogram_global -->
  - Atomic global increments count every key despite collisions.
  - 先修 [atomic_add](../../cuda/memory/atomic_add.cu), [predicated_tail](../execution/predicated_tail.cu)
- [ ] [histogram private](histogram_private.cu) - `sm_80`  <!-- lesson: sm80.combination.histogram.histogram_private -->
  - Block-private shared bins reduce updates to the global histogram; a final atomic merge combines blocks.
  - 先修 [histogram_global](histogram_global.cu), [syncthreads](../../cuda/synchronization/syncthreads.cu), [grid_stride](../execution/grid_stride.cu)
- [ ] [histogram aggregate](histogram_aggregate.cu) - `sm_80`  <!-- lesson: sm80.combination.histogram.histogram_aggregate -->
  - Each thread aggregates runs in a contiguous segment and submits one atomic operation per run.
  - 先修 [histogram_global](histogram_global.cu), [thread_private](../../cuda/memory/thread_private.cu)
- [ ] [Shared expert histogram](expert_route_counts.cu) - `sm_80`  <!-- lesson: sm80.combination.histogram.expert_route_counts -->
  - Top-k expert assignments are counted in shared memory before writing contiguous expert counts.
  - 先修 [histogram_private](histogram_private.cu)
