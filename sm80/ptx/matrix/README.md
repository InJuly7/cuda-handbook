# Ampere / SM80 / ptx / matrix

已学习 4 / 4

- [x] [ldmatrix](ldmatrix.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.ptx.matrix.ldmatrix -->
  - Warp collectively loads 8x8 b16 matrices into packed registers; x1, x2 and x4 select matrix count. Register mapping is verified for all lanes.
  - 先修 [ld_shared](../memory/ld_shared.cu), [syncwarp](../../cuda/synchronization/syncwarp.cu)
- [x] [ldmatrix transpose](ldmatrix_trans.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.ptx.matrix.ldmatrix_trans -->
  - Warp collectively loads 8x8 b16 matrices into packed registers; x1, x2 and x4 select matrix count. Transpose exchanges row and column.
  - 先修 [ldmatrix](ldmatrix.cu)
- [x] [mma.sync f32 accumulator](mma_sync_f32.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.ptx.matrix.mma_sync_f32 -->
  - Each lane contributes packed FP16 input fragments; all 128 output elements equal 16*1*2+1.
  - 先修 [ldmatrix](ldmatrix.cu), [half_conversion](../../cuda/numeric/half_conversion.cu)
- [x] [mma.sync f16 accumulator](mma_sync_f16.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.ptx.matrix.mma_sync_f16 -->
  - Each lane contributes packed FP16 input fragments; all 128 output elements equal 16*1*2+1.
  - 先修 [ldmatrix](ldmatrix.cu), [half_conversion](../../cuda/numeric/half_conversion.cu)
