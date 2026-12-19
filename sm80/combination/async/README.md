# Ampere / SM80 / combination / async

已学习 0 / 1

- [ ] [Double-buffered CUDA streams](stream_pipeline.cu) · `sm_80`  <!-- lesson: sm80.combination.async.stream_pipeline -->
  - Two pinned host buffers and two device buffers allow independent transfer/compute chains. Each stream is synchronized before reusing its slot.
  - 先修 [pinned_host_alloc](../../cuda/runtime/pinned_host_alloc.cu), [stream_flags](../../cuda/runtime/stream_flags.cu), [stream_wait_event](../../cuda/runtime/stream_wait_event.cu)
