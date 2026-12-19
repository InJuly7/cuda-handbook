# Hopper / SM90 / ptx / async

已学习 0 / 3

- [ ] [Bulk global to shared copy](bulk_load.cu) - `sm_90`  <!-- lesson: sm90.ptx.async.bulk_load -->
  - One thread initiates a bulk copy; the transaction barrier completes only after expected bytes arrive.
  - 先修 [mbarrier_parity](../synchronization/mbarrier_parity.cu), [cp_async](../../../sm80/ptx/async/cp_async.cu)
- [ ] [Bulk shared to global copy](bulk_store.cu) - `sm_90`  <!-- lesson: sm90.ptx.async.bulk_store -->
  - Generic shared writes are published to the async proxy by fence; commit and wait complete the bulk store.
  - 先修 [bulk_load](bulk_load.cu)
- [ ] [Async proxy fence for global data](fence_proxy_global.cu) - `sm_90`  <!-- lesson: sm90.ptx.async.fence_proxy_global -->
  - Generic global writes become visible to a subsequent bulk asynchronous global-to-shared transfer.
  - 先修 [bulk_load](bulk_load.cu)
