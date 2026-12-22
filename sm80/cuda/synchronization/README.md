# Ampere / SM80 / cuda / synchronization

已学习 5 / 5

- [x] [Block synchronization](syncthreads.cu) - `sm_80` 12-20 18:31 <!-- lesson: sm80.cuda.synchronization.syncthreads -->
  - All block threads reach the barrier before reading other threads' shared-memory writes.
  - 先修 [shared_memory](../memory/shared_memory.cu)
- [x] [Warp synchronization](syncwarp.cu) - `sm_80` 12-20 18:31 <!-- lesson: sm80.cuda.synchronization.syncwarp -->
  - __syncwarp orders shared memory writes among participating lanes.
  - 先修 [shared_memory](../memory/shared_memory.cu), [warp_size](../execution/warp_size.cu)
- [x] [Device fence with atomic publication](threadfence.cu) - `sm_80` 12-20 20:35 <!-- lesson: sm80.cuda.synchronization.threadfence -->
  - A release device fence before a relaxed atomic store and an acquire device fence after a relaxed atomic load publish the payload.
  - 先修 [atomic_add](../memory/atomic_add.cu), [atomic_exch](../memory/atomic_exch.cu)
- [x] [Cooperative thread block](cooperative_block.cu) - `sm_80` 12-22 08:00 <!-- lesson: sm80.cuda.synchronization.cooperative_block -->
  - A thread block group reports rank and size; its sync makes preceding shared writes visible to other members.
  - 先修 [syncthreads](syncthreads.cu)
- [x] [Cooperative grid synchronization](cooperative_grid.cu) - `sm_80` 12-22 08:22 <!-- lesson: sm80.cuda.synchronization.cooperative_grid -->
  - A cooperatively launched grid supports synchronization across blocks, which permits safe read-after-write between block outputs.
  - 先修 [cooperative_block](cooperative_block.cu), [occupancy](../runtime/occupancy.cu)
