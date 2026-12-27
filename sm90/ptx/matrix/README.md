# Hopper / SM90 / ptx / matrix

已学习 8 / 8

- [x] [stmatrix](stmatrix.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.matrix.stmatrix -->
  - Warp stores packed register fragments into one, two, or four shared-memory matrices; every element is checked.
  - 先修 [ldmatrix](../../../sm80/ptx/matrix/ldmatrix.cu)
- [x] [stmatrix transpose](stmatrix_trans.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.matrix.stmatrix_trans -->
  - Warp stores packed register fragments into one, two, or four shared-memory matrices; every element is checked.
  - 先修 [stmatrix](stmatrix.cu)
- [x] [WGMMA shared/shared](wgmma_ss.cu) - `sm_90a` 12-26 01:10 <!-- lesson: sm90.ptx.matrix.wgmma_ss -->
  - All 128 warpgroup lanes participate. Each of the 512 outputs matches its CPU dot product plus 1. / Fence, group commit and wait establish the async register lifetime.
  - 先修 [mma_sync_f32](../../../sm80/ptx/matrix/mma_sync_f32.cu), [bulk_store](../async/bulk_store.cu)
- [x] [WGMMA register/shared](wgmma_rs.cu) - `sm_90a` 12-26 01:10 <!-- lesson: sm90.ptx.matrix.wgmma_rs -->
  - Each lane packs eight FP16 elements of A into four registers. All 512 outputs match CPU dot products plus 1. / Fence, group commit and wait establish the async register lifetime.
  - 先修 [wgmma_ss](wgmma_ss.cu)
- [x] [WGMMA e4m3.e4m3](wgmma_fp8_ss.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.matrix.wgmma_fp8_ss -->
  - A full 128-thread warpgroup accumulates two shared-memory matrices and waits before reading its four FP32 registers.
  - 先修 [wgmma_ss](wgmma_ss.cu)
- [x] [WGMMA bf16.bf16](wgmma_bf16_ss.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.matrix.wgmma_bf16_ss -->
  - A full 128-thread warpgroup accumulates two shared-memory matrices and waits before reading its four FP32 registers.
  - 先修 [wgmma_ss](wgmma_ss.cu)
- [x] [Register/shared WGMMA e4m3.e4m3](wgmma_fp8_rs.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.matrix.wgmma_fp8_rs -->
  - Four packed A registers and a shared B descriptor produce four FP32 accumulator results per warpgroup lane.
  - 先修 [wgmma_rs](wgmma_rs.cu), [wgmma_fp8_ss](wgmma_fp8_ss.cu)
- [x] [Register/shared WGMMA bf16.bf16](wgmma_bf16_rs.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.matrix.wgmma_bf16_rs -->
  - Four packed A registers and a shared B descriptor produce four FP32 accumulator results per warpgroup lane.
  - 先修 [wgmma_rs](wgmma_rs.cu), [wgmma_bf16_ss](wgmma_bf16_ss.cu)
