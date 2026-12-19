# Ampere / SM80 / ptx / synchronization

已学习 0 / 3

- [ ] [Named CTA barrier](bar_sync.cu) - `sm_80`  <!-- lesson: sm80.ptx.synchronization.bar_sync -->
  - bar.sync waits for its specified participating threads and orders their shared writes.
  - 先修 [syncthreads](../../cuda/synchronization/syncthreads.cu)
- [ ] [mbarrier arrival and state](mbarrier_arrive.cu) - `sm_80`  <!-- lesson: sm80.ptx.synchronization.mbarrier_arrive -->
  - One arrival per lane completes the phase; test_wait on the state waits for all shared writes.
  - 先修 [bar_sync](bar_sync.cu), [cvta_generic_to_shared](../../cuda/memory/cvta_generic_to_shared.cu)
- [ ] [Split CTA named barrier](bar_arrive.cu) - `sm_80`  <!-- lesson: sm80.ptx.synchronization.bar_arrive -->
  - A producer warp arrives without waiting; consumer warp waits for both warps before reading shared payload.
  - 先修 [bar_sync](bar_sync.cu)
