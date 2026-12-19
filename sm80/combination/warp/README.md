# Ampere / SM80 / combination / warp

已学习 0 / 3

- [ ] [Warp shuffle reduction](warp_reduce.cu) - `sm_80`  <!-- lesson: sm80.combination.warp.warp_reduce -->
  - XOR shuffle tree sums one value from each lane; all 32 lanes receive the same sum.
  - 先修 [shfl_xor_sync](../../cuda/warp/shfl_xor_sync.cu)
- [ ] [Divergent and converged warp branches](warp_divergence.cu) - `sm_80`  <!-- lesson: sm80.combination.warp.warp_divergence -->
  - Lanes may take distinct control paths; reconvergence permits a subsequent full-warp collective.
  - 先修 [shfl_sync](../../cuda/warp/shfl_sync.cu), [syncwarp](../../cuda/synchronization/syncwarp.cu)
- [ ] [Warp predicate compaction](warp_compaction.cu) - `sm_80`  <!-- lesson: sm80.combination.warp.warp_compaction -->
  - Ballot plus population count produces a unique compacted index for every selected lane, a building block for partitioning points.
  - 先修 [ballot_sync](../../cuda/warp/ballot_sync.cu), [popc](../../cuda/numeric/popc.cu), [radix_partition](../sorting/radix_partition.cu)
