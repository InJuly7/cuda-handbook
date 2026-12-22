# Ampere / SM80 / combination / scan

已学习 5 / 9

- [x] [Kogge-Stone inclusive scan](kogge_stone.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.kogge_stone -->
  - Double-buffered shared storage prevents read/write races at each doubling step; output equals a serial prefix sum.
  - 先修 [block_reduction](../reduction/block_reduction.cu)
- [ ] [Brent-Kung work-efficient inclusive scan](brent_kung.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.brent_kung -->
  - Upsweep accumulates partial subtrees; reverse distribution fills prefix sums for other nodes.
  - 先修 [kogge_stone](kogge_stone.cu)
- [x] [Inclusive to exclusive prefix scan](scan_exclusive.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.scan_exclusive -->
  - Warp shuffle computes an inclusive prefix, then each lane subtracts its original element to obtain an exclusive prefix.
  - 先修 [kogge_stone](kogge_stone.cu), [shfl_up_sync](../../cuda/warp/shfl_up_sync.cu)
- [x] [Three-phase coarsened scan](scan_coarsened.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.scan_coarsened -->
  - Lanes scan local groups, collectively scan group totals, then add the previous group prefix to local results.
  - 先修 [scan_exclusive](scan_exclusive.cu), [thread_private](../../cuda/memory/thread_private.cu)
- [x] [Multi-block hierarchical prefix scan](scan_hierarchical.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.scan_hierarchical -->
  - Each block produces an inclusive scan and a block sum. A second stage scans block totals; a third stage adds offsets.
  - 先修 [scan_coarsened](scan_coarsened.cu), [device_synchronize](../../cuda/runtime/device_synchronize.cu)
- [x] [Single-launch cooperative scan](scan_cooperative.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.scan_cooperative -->
  - Block scans publish totals to global memory; a grid barrier allows all blocks to add prefix offsets without unsafe scheduling assumptions.
  - 先修 [scan_hierarchical](scan_hierarchical.cu), [cooperative_grid](../../cuda/synchronization/cooperative_grid.cu)
- [ ] [Adjacent-block single-pass scan](scan_adjacent.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.scan_adjacent -->
  - A logical block index is assigned through an atomic counter. Release/acquire publication transfers one prefix between neighboring resident blocks.
  - 先修 [scan_cooperative](scan_cooperative.cu), [threadfence](../../cuda/synchronization/threadfence.cu), [atomic_add](../../cuda/memory/atomic_add.cu)
- [ ] [Nucleus sampling prefix cutoff](top_p_cutoff.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.top_p_cutoff -->
  - After sorting probabilities descending, the minimal prefix reaching the requested probability mass is retained.
  - 先修 [kogge_stone](kogge_stone.cu)
- [ ] [Expert prefix offsets and padded tiles](expert_prefix_offsets.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.expert_prefix_offsets -->
  - Exclusive token offsets and tile-rounded row offsets form compact and padded expert ranges.
  - 先修 [expert_route_counts](../histogram/expert_route_counts.cu), [scan_exclusive](scan_exclusive.cu)
