# Blackwell / combination / numeric

已学习 0 / 1

- [ ] [MXFP8 block quantization with UE8M0 scale](mxfp8_quant.cu) - `sm_100a`  <!-- lesson: blackwell.combination.numeric.mxfp8_quant -->
  - A group of 32 elements derives an exponent-only upward-rounded scale and uses it to quantize E4M3 values without overflow.
  - 先修 [e8m0_scale](../../cuda/numeric/e8m0_scale.cu), [fp8_block_quant](../../../sm90/combination/numeric/fp8_block_quant.cu)
