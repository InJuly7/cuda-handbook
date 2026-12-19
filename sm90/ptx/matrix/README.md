# Hopper / SM90 / ptx / matrix

已学习 0 / 4

- [ ] [stmatrix](stmatrix.cu) · `sm_90`  <!-- lesson: sm90.ptx.matrix.stmatrix -->
  - Warp stores packed register fragments into one, two, or four shared-memory matrices; every element is checked.
  - 先修 [ldmatrix](../../../sm80/ptx/matrix/ldmatrix.cu)
- [ ] [stmatrix transpose](stmatrix_trans.cu) · `sm_90`  <!-- lesson: sm90.ptx.matrix.stmatrix_trans -->
  - Warp stores packed register fragments into one, two, or four shared-memory matrices; every element is checked.
  - 先修 [stmatrix](stmatrix.cu)
- [ ] [WGMMA shared/shared](wgmma_ss.cu) · `sm_90a`  <!-- lesson: sm90.ptx.matrix.wgmma_ss -->
  - All 128 warpgroup lanes participate; all accumulator values match 16*1*2+1. / Fence, group commit and wait establish the async register lifetime.
  - 先修 [mma_sync_f32](../../../sm80/ptx/matrix/mma_sync_f32.cu), [bulk_store](../async/bulk_store.cu)
- [ ] [WGMMA register/shared](wgmma_rs.cu) · `sm_90a`  <!-- lesson: sm90.ptx.matrix.wgmma_rs -->
  - All 128 warpgroup lanes participate; all accumulator values match 16*1*2+1. / Fence, group commit and wait establish the async register lifetime.
  - 先修 [wgmma_ss](wgmma_ss.cu)
