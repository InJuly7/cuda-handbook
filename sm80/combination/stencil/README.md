# Ampere / SM80 / combination / stencil

已学习 0 / 3

- [ ] [Seven-point 3D stencil](stencil_3d.cu) · `sm_80`  <!-- lesson: sm80.combination.stencil.stencil_3d -->
  - One thread updates each interior point; fixed boundary values remain unchanged.
  - 先修 [dim3](../../cuda/execution/dim3.cu), [convolution_direct](../image/convolution_direct.cu)
- [ ] [Shared-memory stencil plane](stencil_shared_plane.cu) · `sm_80`  <!-- lesson: sm80.combination.stencil.stencil_shared_plane -->
  - Each block stages one complete xy plane and reads adjacent z planes; all lanes synchronize before using shared neighbors.
  - 先修 [stencil_3d](stencil_3d.cu), [syncthreads](../../cuda/synchronization/syncthreads.cu)
- [ ] [Rolling stencil register tile](stencil_register_rolling.cu) · `sm_80`  <!-- lesson: sm80.combination.stencil.stencil_register_rolling -->
  - One thread sweeps z; previous, current and next input values are rolled through registers across iterations.
  - 先修 [stencil_shared_plane](stencil_shared_plane.cu), [thread_private](../../cuda/memory/thread_private.cu)
