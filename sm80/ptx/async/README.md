# Ampere / SM80 / ptx / async

已学习 5 / 5

- [x] [cp.async](cp_async.cu) - `sm_80` 12-21 14:42 <!-- lesson: sm80.ptx.async.cp_async -->
  - Each lane submits a 4-byte global-to-shared copy; committing and waiting exposes its result.
  - 先修 [cvta_generic_to_shared](../../cuda/memory/cvta_generic_to_shared.cu), [syncwarp](../../cuda/synchronization/syncwarp.cu), [memcpy](../../cuda/runtime/memcpy.cu)
- [x] [cp.async.cg](cp_async_cg.cu) - `sm_80` 12-21 14:54 <!-- lesson: sm80.ptx.async.cp_async_cg -->
  - A .cg 16-byte copy with L2 prefetch hint becomes readable after wait_all.
  - 先修 [cp_async](cp_async.cu)
- [x] [cp.async source-size zero fill](cp_async_zero_fill.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.async.cp_async_zero_fill -->
  - An eight-byte source size copies valid bytes and zero-fills the remainder of a 16-byte destination.
  - 先修 [cp_async_cg](cp_async_cg.cu)
- [x] [cp.async with explicit L2 policy](cp_async_cache_policy.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.async.cp_async_cache_policy -->
  - A cache-policy descriptor can be supplied to cp.async while preserving a 16-byte copy.
  - 先修 [cp_async_cg](cp_async_cg.cu)
- [x] [4-byte cp.async zero fill](cp_async_ca_zero_fill.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.async.cp_async_ca_zero_fill -->
  - Source size zero suppresses the source read and writes a zero into the destination.
  - 先修 [cp_async](cp_async.cu)
