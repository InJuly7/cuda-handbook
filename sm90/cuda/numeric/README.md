# Hopper / SM90 / cuda / numeric

已学习 4 / 4

- [x] [FP8 conversion](fp8_conversion.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.numeric.fp8_conversion -->
  - Finite exactly representable numbers survive E4M3 and E5M2 conversions.
  - 先修 [half_conversion](../../../sm80/cuda/numeric/half_conversion.cu)
- [x] [FP8 raw conversion](fp8_raw_conversion.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.numeric.fp8_raw_conversion -->
  - Raw FP8 encoding of 1.0 in E4M3 is 0x38; conversion to half preserves the value.
  - 先修 [fp8_conversion](fp8_conversion.cu)
- [x] [Packed FP8 conversion](fp8x2_conversion.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.numeric.fp8x2_conversion -->
  - Two E4M3 values are packed into a 16-bit result.
  - 先修 [fp8_raw_conversion](fp8_raw_conversion.cu)
- [x] [Packed FP8 x4 conversion](fp8x4_conversion.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.numeric.fp8x4_conversion -->
  - A packed E4M3 vector round trips four exactly representable float and BF16 inputs.
  - 先修 [fp8x2_conversion](fp8x2_conversion.cu)
