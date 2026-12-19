# Blackwell / ptx / matrix

已学习 0 / 6

- [ ] [SM120 block-scaled MMA](mma_block_scaled.cu) - `sm_120a`  <!-- lesson: blackwell.ptx.matrix.mma_block_scaled -->
  - Warp-level FP4 block-scaled MMA takes packed E2M1 fragments and UE4M3 scale factors; all unit inputs should sum to 64.
  - 先修 [cvt_fp4](../numeric/cvt_fp4.cu), [mma_sync_f32](../../../sm80/ptx/matrix/mma_sync_f32.cu)
- [ ] [SM100 Tensor Core MMA](tcgen05_mma.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.matrix.tcgen05_mma -->
  - A single thread issues FP16 128x8x16 MMA into tensor memory; mbarrier completion precedes four-warp tensor-memory loads.
  - 先修 [tmem_store_load](../tensor_memory/tmem_store_load.cu), [wgmma_ss](../../../sm90/ptx/matrix/wgmma_ss.cu), [mbarrier_parity](../../../sm90/ptx/synchronization/mbarrier_parity.cu)
- [ ] [Sub-byte ldmatrix](ldmatrix_fp4.cu) - `sm_120a`  <!-- lesson: blackwell.ptx.matrix.ldmatrix_fp4 -->
  - Load eight rows of sixteen packed four-bit elements with 64 bits of padding per row; unpack each element into a byte.
  - 先修 [ldmatrix](../../../sm80/ptx/matrix/ldmatrix.cu), [cvt_fp4](../numeric/cvt_fp4.cu)
- [ ] [MXFP8 block-scaled MMA](mma_mxfp8.cu) - `sm_120a`  <!-- lesson: blackwell.ptx.matrix.mma_mxfp8 -->
  - A warp multiplies E4M3 matrices with UE8M0 scaling and FP32 accumulation using the 16x8x32 shape.
  - 先修 [e8m0_scale](../../cuda/numeric/e8m0_scale.cu), [mma_block_scaled](mma_block_scaled.cu)
- [ ] [CTA-pair TCGEN05 MMA](tcgen05_mma_2cta.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.matrix.tcgen05_mma_2cta -->
  - Two CTA warps allocate TMEM collectively; the pair leader issues a dense matrix multiply and multicasts completion to both CTA barriers.
  - 先修 [tcgen05_mma](tcgen05_mma.cu), [cluster_barrier_remote](../../../sm90/ptx/synchronization/cluster_barrier_remote.cu)
- [ ] [MXFP8 x MXFP4 block-scaled MMA](mma_mxfp8_mxfp4.cu) - `sm_120a`  <!-- lesson: blackwell.ptx.matrix.mma_mxfp8_mxfp4 -->
  - E4M3 activations and E2M1 weight operands share the same exponent-only scaling interface.
  - 先修 [mma_mxfp8](mma_mxfp8.cu), [ldmatrix_fp4](ldmatrix_fp4.cu)
