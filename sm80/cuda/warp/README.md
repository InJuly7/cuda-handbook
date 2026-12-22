# Ampere / SM80 / cuda / warp

已学习 10 / 10

- [x] [Active warp lanes](active_mask.cu) - `sm_80` 12-20 19:00 <!-- lesson: sm80.cuda.warp.active_mask -->
  - All lanes in a converged full warp are active.
  - 先修 [warp_size](../execution/warp_size.cu)
- [x] [shfl sync](shfl_sync.cu) - `sm_80` 12-20 19:14 <!-- lesson: sm80.cuda.warp.shfl_sync -->
  - A source lane broadcasts its register to all participating lanes.
  - 先修 [active_mask](active_mask.cu)
- [x] [shfl xor sync](shfl_xor_sync.cu) - `sm_80` 12-20 19:23 <!-- lesson: sm80.cuda.warp.shfl_xor_sync -->
  - XOR shuffle exchanges paired lane registers.
  - 先修 [active_mask](active_mask.cu)
- [x] [shfl up sync](shfl_up_sync.cu) - `sm_80` 12-20 19:44 <!-- lesson: sm80.cuda.warp.shfl_up_sync -->
  - Up shuffle reads an earlier lane; the boundary lane retains its own value.
  - 先修 [active_mask](active_mask.cu)
- [x] [shfl down sync](shfl_down_sync.cu) - `sm_80` 12-20 19:44 <!-- lesson: sm80.cuda.warp.shfl_down_sync -->
  - Down shuffle reads a later lane; the boundary lane retains its own value.
  - 先修 [active_mask](active_mask.cu)
- [x] [ballot sync](ballot_sync.cu) - `sm_80` 12-20 20:04 <!-- lesson: sm80.cuda.warp.ballot_sync -->
  - Ballot encodes predicate results into lane bits.
  - 先修 [active_mask](active_mask.cu)
- [x] [any sync](any_sync.cu) - `sm_80` 12-20 20:04 <!-- lesson: sm80.cuda.warp.any_sync -->
  - Any is true for every participating lane if at least one predicate is true.
  - 先修 [active_mask](active_mask.cu)
- [x] [all sync](all_sync.cu) - `sm_80` 12-20 20:04 <!-- lesson: sm80.cuda.warp.all_sync -->
  - All is false for every participating lane when one predicate is false.
  - 先修 [active_mask](active_mask.cu)
- [x] [reduce add sync](reduce_add_sync.cu) - `sm_80` 12-20 20:35 <!-- lesson: sm80.cuda.warp.reduce_add_sync -->
  - SM80 warp integer reduction sums input array elements from all participating lanes and returns the same sum to each lane.
  - 先修 [active_mask](active_mask.cu)
- [x] [Cooperative tile partition](tiled_partition.cu) - `sm_80` 12-22 08:22 <!-- lesson: sm80.cuda.warp.tiled_partition -->
  - tiled_partition<8> maps successive groups of eight threads to independent tiles; shuffle broadcasts within a tile.
  - 先修 [cooperative_block](../synchronization/cooperative_block.cu), [shfl_sync](shfl_sync.cu)
