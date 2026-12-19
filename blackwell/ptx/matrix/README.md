# Blackwell / ptx / matrix

已学习 0 / 3

- [ ] [SM120 block-scaled MMA](mma_block_scaled.cu) · `sm_120a`  <!-- lesson: blackwell.ptx.matrix.mma_block_scaled -->
  - Warp-level FP4 block-scaled MMA takes packed E2M1 fragments and UE4M3 scale factors; all unit inputs should sum to 64.
  - 先修 [cvt_fp4](../numeric/cvt_fp4.cu), [mma_sync_f32](../../../sm80/ptx/matrix/mma_sync_f32.cu)
- [ ] [SM100 Tensor Core MMA](tcgen05_mma.cu) · `sm_100a`  <!-- lesson: blackwell.ptx.matrix.tcgen05_mma -->
  - A single thread issues FP16 128x8x16 MMA into tensor memory; mbarrier completion precedes four-warp tensor-memory loads.
  - 先修 [tmem_store_load](../tensor_memory/tmem_store_load.cu), [wgmma_ss](../../../sm90/ptx/matrix/wgmma_ss.cu), [mbarrier_parity](../../../sm90/ptx/synchronization/mbarrier_parity.cu)
- [ ] [Sub-byte ldmatrix](ldmatrix_fp4.cu) · `sm_120a`  <!-- lesson: blackwell.ptx.matrix.ldmatrix_fp4 -->
  - Load eight rows of sixteen packed four-bit elements with 64 bits of padding per row; unpack each element into a byte.
  - 先修 [ldmatrix](../../../sm80/ptx/matrix/ldmatrix.cu), [cvt_fp4](../numeric/cvt_fp4.cu)
