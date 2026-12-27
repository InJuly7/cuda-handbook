# Hopper / SM90 / combination / reduction

已学习 1 / 1

- [x] [RMSNorm with two FP8 output scales](rmsnorm_multi_scale.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.reduction.rmsnorm_multi_scale -->
  - One FP32 normalized value is reused for two distinct FP8 quantization scales.
  - 先修 [rmsnorm](../../../sm80/combination/reduction/rmsnorm.cu), [fp8_conversion](../../cuda/numeric/fp8_conversion.cu)
