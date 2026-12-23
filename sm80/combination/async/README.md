# Ampere / SM80 / combination / async

已学习 2 / 2

- [x] [Double-buffered CUDA streams](stream_pipeline.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.async.stream_pipeline -->
  - Two pinned host buffers and two device buffers allow independent transfer/compute chains. Each stream is synchronized before reusing its slot.
  - 先修 [pinned_host_alloc](../../cuda/runtime/pinned_host_alloc.cu), [stream_flags](../../cuda/runtime/stream_flags.cu), [stream_wait_event](../../cuda/runtime/stream_wait_event.cu)
- [x] [Two-stage cp.async pipeline](cp_async_double_buffer.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.async.cp_async_double_buffer -->
  - Wait-group 1 exposes the oldest committed tile while the newer group can remain pending; the final wait exposes the second tile.
  - 先修 [cp_async](../../ptx/async/cp_async.cu)
