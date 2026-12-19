# Ampere / SM80 / combination / reduction

已学习 0 / 2

- [ ] [Shared-memory reduction tree](block_reduction.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.block_reduction -->
  - A balanced tree reduces 64 inputs with adjacent-lane active groups and shared synchronization between levels.
  - 先修 [syncthreads](../../cuda/synchronization/syncthreads.cu), [thread_private](../../cuda/memory/thread_private.cu)
- [ ] [Hierarchical coarsened reduction](coarsened_reduction.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.coarsened_reduction -->
  - Each lane sums a strided subset in registers; each block reduces once and contributes one atomic addition.
  - 先修 [block_reduction](block_reduction.cu), [grid_stride](../execution/grid_stride.cu), [atomic_add](../../cuda/memory/atomic_add.cu)
