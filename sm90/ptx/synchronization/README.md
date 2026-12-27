# Hopper / SM90 / ptx / synchronization

已学习 4 / 4

- [x] [mbarrier phase parity](mbarrier_parity.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.synchronization.mbarrier_parity -->
  - Repeated arrivals complete consecutive phases; try_wait.parity tests the old parity.
  - 先修 [mbarrier_arrive](../../../sm80/ptx/synchronization/mbarrier_arrive.cu)
- [x] [Nonblocking mbarrier.test_wait parity](mbarrier_test_parity.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.synchronization.mbarrier_test_parity -->
  - Test-wait can observe an unfinished phase without blocking and then report the completed phase after arrival.
  - 先修 [mbarrier_parity](mbarrier_parity.cu)
- [x] [Remote cluster mbarrier arrival](cluster_barrier_remote.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.ptx.synchronization.cluster_barrier_remote -->
  - Two CTAs map each other shared addresses and send a remote mbarrier arrival; each waits for its local phase to complete.
  - 先修 [cluster_group](../../cuda/cluster/cluster_group.cu), [mbarrier_parity](mbarrier_parity.cu)
- [x] [Remote cluster mbarrier transaction](cluster_barrier_tx.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.ptx.synchronization.cluster_barrier_tx -->
  - A remote arrival registers four expected bytes; an asynchronous cluster store completes that transaction and releases the waiting CTA.
  - 先修 [cluster_barrier_remote](cluster_barrier_remote.cu), [bulk_load](../async/bulk_load.cu)
