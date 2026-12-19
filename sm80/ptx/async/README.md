# Ampere / SM80 / ptx / async

已学习 0 / 2

- [ ] [cp.async](cp_async.cu) - `sm_80`  <!-- lesson: sm80.ptx.async.cp_async -->
  - Each lane submits a 4-byte global-to-shared copy; committing and waiting exposes its result.
  - 先修 [cvta_generic_to_shared](../../cuda/memory/cvta_generic_to_shared.cu), [syncwarp](../../cuda/synchronization/syncwarp.cu), [memcpy](../../cuda/runtime/memcpy.cu)
- [ ] [cp.async.cg](cp_async_cg.cu) - `sm_80`  <!-- lesson: sm80.ptx.async.cp_async_cg -->
  - A .cg 16-byte copy with L2 prefetch hint becomes readable after wait_all.
  - 先修 [cp_async](cp_async.cu)
