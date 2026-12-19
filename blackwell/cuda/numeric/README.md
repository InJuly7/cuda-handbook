# Blackwell / cuda / numeric

已学习 0 / 2

- [ ] [UE8M0 scale rounding](e8m0_scale.cu) - `sm_100a`  <!-- lesson: blackwell.cuda.numeric.e8m0_scale -->
  - Positive powers of two encode as exponent-only scales, and round-up maps a non-power-of-two scale to the next power.
  - 先修 [fp8_conversion](../../../sm90/cuda/numeric/fp8_conversion.cu)
- [ ] [CUDA packed float2 multiplication](float2_mul_intrinsic.cu) - `sm_100a`  <!-- lesson: blackwell.cuda.numeric.float2_mul_intrinsic -->
  - The CUDA __fmul2_rn intrinsic computes two FP32 products in one packed operation.
  - 先修 [float2_vector](../../../sm80/cuda/numeric/float2_vector.cu)
