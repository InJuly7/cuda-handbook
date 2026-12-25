# Hopper / SM90 / combination / numeric

已学习 4 / 4

- [x] [Half-warp FP8 block quantization](fp8_block_quant.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.combination.numeric.fp8_block_quant -->
  - Independent half-warps derive FP8 E4M3 scale from maximum magnitude and reconstruct their values.
  - 先修 [fp8_conversion](../../cuda/numeric/fp8_conversion.cu), [half_warp_max](../../../sm80/combination/warp/half_warp_max.cu)
- [x] [Scaled FP8 vector body plus scalar tail](fp8_scale_tail.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.combination.numeric.fp8_scale_tail -->
  - Four-element vector conversion and scalar cleanup cover a non-aligned logical length without writing its sentinel.
  - 先修 [fp8x4_conversion](../../cuda/numeric/fp8x4_conversion.cu), [predicated_tail](../../../sm80/combination/execution/predicated_tail.cu)
- [x] [Fused SiLU, multiply and scaled FP8 output](fused_silu_fp8.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.combination.numeric.fused_silu_fp8 -->
  - Gate, up projection, and output scaling are applied in registers before FP8 conversion.
  - 先修 [silu_gate](../../../sm80/combination/numeric/silu_gate.cu), [fp8_conversion](../../cuda/numeric/fp8_conversion.cu)
- [x] [Per-head FP8 KV-cache scaling](kv_fp8_per_head.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.combination.numeric.kv_fp8_per_head -->
  - A warp computes head-wide max magnitude and saves a scale alongside its FP8 cache values.
  - 先修 [fp8_block_quant](fp8_block_quant.cu), [paged_kv_cache](../../../sm80/combination/memory/paged_kv_cache.cu)
