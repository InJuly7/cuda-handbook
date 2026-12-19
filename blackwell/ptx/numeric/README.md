# Blackwell / ptx / numeric

已学习 0 / 2

- [ ] [Packed FP4 conversion](cvt_fp4.cu) - `sm_120a`  <!-- lesson: blackwell.ptx.numeric.cvt_fp4 -->
  - Two exactly representable FP32 inputs convert to packed E2M1 values; 1.0 encodes as 2, 2.0 as 4.
  - 先修 [fp8_raw_conversion](../../../sm90/cuda/numeric/fp8_raw_conversion.cu), [mov_b32](../../../sm80/ptx/numeric/mov_b32.cu)
- [ ] [Packed FP32 pair SIMD](f32x2.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.numeric.f32x2 -->
  - Two FP32 products and two fused multiply-adds are computed with independent lanes in a 64-bit register.
  - 先修 [float2_vector](../../../sm80/cuda/numeric/float2_vector.cu), [fmaf_rn](../../../sm80/cuda/numeric/fmaf_rn.cu)
