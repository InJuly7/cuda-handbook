# Ampere / SM80 / combination / numeric

已学习 0 / 3

- [ ] [Fused versus separately rounded operations](fma_rounding.cu) · `sm_80`  <!-- lesson: sm80.combination.numeric.fma_rounding -->
  - For inputs near one, FMA retains a product residual that a separately rounded multiply discards.
  - 先修 [rounding_modes](../../cuda/numeric/rounding_modes.cu), [fmaf_rn](../../cuda/numeric/fmaf_rn.cu)
- [ ] [Floating-point addition order](fp_order.cu) · `sm_80`  <!-- lesson: sm80.combination.numeric.fp_order -->
  - Changing association alters the rounding error; pairwise summation can preserve terms that sequential accumulation loses.
  - 先修 [rounding_modes](../../cuda/numeric/rounding_modes.cu), [block_reduction](../reduction/block_reduction.cu)
- [ ] [Shared Gaussian elimination with partial pivoting](gaussian_pivot.cu) · `sm_80`  <!-- lesson: sm80.combination.numeric.gaussian_pivot -->
  - A lane selects and swaps the largest-magnitude pivot row; remaining lanes eliminate their rows between block-wide barriers.
  - 先修 [block_reduction](../reduction/block_reduction.cu), [double_precision](../../cuda/numeric/double_precision.cu)
