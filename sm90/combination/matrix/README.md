# Hopper / SM90 / combination / matrix

已学习 3 / 3

- [x] [FP8 attention per-token QK and per-head V scales](attention_fp8_scales.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.matrix.attention_fp8_scales -->
  - QK dot products are corrected by independent token scales before stable softmax; V uses its separate head scale.
  - 先修 [kv_fp8_per_head](../numeric/kv_fp8_per_head.cu), [online_softmax](../../../sm80/combination/matrix/online_softmax.cu)
- [x] [Probability scaling before FP8 PV multiplication](attention_fp8_probability.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.matrix.attention_fp8_probability -->
  - Scale softmax weights into FP8 dynamic range, multiply by V, and apply the reciprocal scale after accumulation.
  - 先修 [attention_fp8_scales](attention_fp8_scales.cu)
- [x] [Per-tensor scaled FP8 GEMM epilogue](fp8_per_tensor_gemm.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.matrix.fp8_per_tensor_gemm -->
  - A single product of tensor scales corrects the accumulated FP8 dot product before BF16 output conversion.
  - 先修 [fp8_conversion](../../cuda/numeric/fp8_conversion.cu), [splitk_reduce](../../../sm80/combination/matrix/splitk_reduce.cu)
