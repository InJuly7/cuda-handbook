# Ampere / SM80 / combination / sorting

已学习 0 / 8

- [ ] [Stable parallel merge using co-rank](merge_corank.cu) · `sm_80`  <!-- lesson: sm80.combination.sorting.merge_corank -->
  - Binary-search co-rank identifies the next item from two sorted arrays; equality favors the left input.
  - 先修 [predicated_tail](../execution/predicated_tail.cu)
- [ ] [Tiled shared-memory merge](merge_tiled.cu) · `sm_80`  <!-- lesson: sm80.combination.sorting.merge_tiled -->
  - Block-level co-ranks delimit the portions of both inputs needed for a contiguous output tile; threads merge from staged slices.
  - 先修 [merge_corank](merge_corank.cu), [syncthreads](../../cuda/synchronization/syncthreads.cu)
- [ ] [Circular shared-memory merge buffers](merge_ring_buffer.cu) · `sm_80`  <!-- lesson: sm80.combination.sorting.merge_ring_buffer -->
  - Four-output chunks load bounded input windows into shared ring slots indexed modulo capacity; co-rank locates each next record.
  - 先修 [merge_tiled](merge_tiled.cu), [syncwarp](../../cuda/synchronization/syncwarp.cu)
- [ ] [Stable radix bit partition](radix_partition.cu) · `sm_80`  <!-- lesson: sm80.combination.sorting.radix_partition -->
  - Ballot and popcount compute a stable destination rank within zero and one buckets, without atomics.
  - 先修 [ballot_sync](../../cuda/warp/ballot_sync.cu), [popc](../../cuda/numeric/popc.cu), [scan_exclusive](../scan/scan_exclusive.cu)
- [ ] [Stable two-bit radix sort](radix_sort.cu) · `sm_80`  <!-- lesson: sm80.combination.sorting.radix_sort -->
  - Each two-bit pass uses four stable bucket ballots and a shared-memory reorder; the final index order sorts all key bits.
  - 先修 [radix_partition](radix_partition.cu), [syncwarp](../../cuda/synchronization/syncwarp.cu)
- [ ] [Parallel bottom-up merge sort](merge_sort.cu) · `sm_80`  <!-- lesson: sm80.combination.sorting.merge_sort -->
  - Each level merges disjoint sorted runs in shared memory; equal keys preserve original index order.
  - 先修 [merge_corank](merge_corank.cu), [syncwarp](../../cuda/synchronization/syncwarp.cu)
- [ ] [Circular merge with retained inputs](merge_ring_refill.cu) · `sm_80`  <!-- lesson: sm80.combination.sorting.merge_ring_refill -->
  - Two bounded shared ring buffers retain unconsumed input records across chunks; only the newly opened tail slots are refilled.
  - 先修 [merge_ring_buffer](merge_ring_buffer.cu)
- [ ] [Two records per lane in radix sort](radix_coarsened.cu) · `sm_80`  <!-- lesson: sm80.combination.sorting.radix_coarsened -->
  - Warp prefix scans count two local records per lane for every digit, keeping the sort stable while each lane processes multiple keys.
  - 先修 [radix_sort](radix_sort.cu), [scan_coarsened](../scan/scan_coarsened.cu)
