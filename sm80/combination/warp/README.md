# Ampere / SM80 / combination / warp

已学习 3 / 5

- [x] [Warp shuffle reduction](warp_reduce.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.combination.warp.warp_reduce -->
  - XOR shuffle tree sums one value from each lane; all 32 lanes receive the same sum.
  - 先修 [shfl_xor_sync](../../cuda/warp/shfl_xor_sync.cu)
- [x] [Divergent and converged warp branches](warp_divergence.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.warp.warp_divergence -->
  - Lanes may take distinct control paths; reconvergence permits a subsequent full-warp collective.
  - 先修 [shfl_sync](../../cuda/warp/shfl_sync.cu), [syncwarp](../../cuda/synchronization/syncwarp.cu)
- [x] [Warp predicate compaction](warp_compaction.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.warp.warp_compaction -->
  - Ballot plus population count produces a unique compacted index for every selected lane, a building block for partitioning points.
  - 先修 [ballot_sync](../../cuda/warp/ballot_sync.cu), [popc](../../cuda/numeric/popc.cu), [radix_partition](../sorting/radix_partition.cu)
- [ ] [Contiguous and strided subwarp reduction](subwarp_reduce.cu) - `sm_80`  <!-- lesson: sm80.combination.warp.subwarp_reduce -->
  - XOR masks 1,2 reduce contiguous groups of four while masks 4,8,16 reduce the eight lanes sharing a residue modulo four.
  - 先修 [warp_reduce](warp_reduce.cu)
- [ ] [Half-warp maximum](half_warp_max.cu) - `sm_80`  <!-- lesson: sm80.combination.warp.half_warp_max -->
  - Width 16 partitions the warp into independent reductions; each lane receives its partition maximum.
  - 先修 [warp_reduce](warp_reduce.cu)
