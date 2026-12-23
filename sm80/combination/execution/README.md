# Ampere / SM80 / combination / execution

已学习 4 / 7

- [x] [Bounds checked launch](predicated_tail.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.combination.execution.predicated_tail -->
  - A ceiling-divided launch covers all logical elements and guards surplus threads.
  - 先修 [thread_index](../../cuda/execution/thread_index.cu)
- [x] [Vector addition over a partial final block](vector_add.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.combination.execution.vector_add -->
  - Independent output elements are calculated by parallel threads; ceil division covers all elements and the final block guards excess lanes.
  - 先修 [predicated_tail](predicated_tail.cu), [memcpy](../../cuda/runtime/memcpy.cu)
- [x] [Grid-stride loop](grid_stride.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.combination.execution.grid_stride -->
  - Each lane processes a disjoint arithmetic progression; a fixed grid handles a nonmultiple of block size.
  - 先修 [predicated_tail](predicated_tail.cu), [grid_dim](../../cuda/execution/grid_dim.cu)
- [ ] [Linearization of multidimensional lanes](warp_linearization.cu) - `sm_80`  <!-- lesson: sm80.combination.execution.warp_linearization -->
  - Lane number follows the x-fastest linear thread index modulo warp size even when the block is two-dimensional.
  - 先修 [dim3](../../cuda/execution/dim3.cu), [laneid](../../ptx/execution/laneid.cu)
- [ ] [Recursive device work decomposition](recursive_device_launch.cu) - `sm_80`  <!-- lesson: sm80.combination.execution.recursive_device_launch -->
  - A device kernel recursively divides an uneven interval until each child can fill its small disjoint output range.
  - 先修 [device_launch](../../cuda/execution/device_launch.cu), [pending_launch_limit](../../cuda/runtime/pending_launch_limit.cu)
- [ ] [Adaptive child grid sizes](adaptive_child_grid.cu) - `sm_80`  <!-- lesson: sm80.combination.execution.adaptive_child_grid -->
  - Parent threads select different sample counts from device data and launch independent child grids for disjoint output segments.
  - 先修 [device_fire_forget](../../cuda/execution/device_fire_forget.cu), [predicated_tail](predicated_tail.cu)
- [x] [Persistent CTA work queue](persistent_work_queue.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.execution.persistent_work_queue -->
  - Several CTAs claim unique logical work items from one atomic counter until the queue is exhausted.
  - 先修 [atomic_add](../../cuda/memory/atomic_add.cu), [grid_stride](grid_stride.cu)
