# Hopper / SM90 / combination / async

已学习 2 / 2

- [x] [Two-stage barrier ring with phase reuse](mbarrier_ring.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.async.mbarrier_ring -->
  - Double buffer with per-slot phase parity: prefetch the next tile before waiting, then finish all warp reads before reuse.
  - 先修 [fence_proxy_global](../../ptx/async/fence_proxy_global.cu), [mbarrier_test_parity](../../ptx/synchronization/mbarrier_test_parity.cu)
- [x] [Warp-specialized producer and consumer ring](warp_specialized_pipeline.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.async.warp_specialized_pipeline -->
  - A producer warp issues bulk copies into alternating slots while a consumer warpgroup waits for ready parity and returns the slot through a second barrier.
  - 先修 [mbarrier_ring](mbarrier_ring.cu), [named_warpgroup_barrier](../../../sm80/ptx/synchronization/named_warpgroup_barrier.cu)
