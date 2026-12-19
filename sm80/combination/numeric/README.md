# Ampere / SM80 / combination / numeric

已学习 0 / 11

- [ ] [Fused versus separately rounded operations](fma_rounding.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.fma_rounding -->
  - For inputs near one, FMA retains a product residual that a separately rounded multiply discards.
  - 先修 [rounding_modes](../../cuda/numeric/rounding_modes.cu), [fmaf_rn](../../cuda/numeric/fmaf_rn.cu)
- [ ] [Floating-point addition order](fp_order.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.fp_order -->
  - Changing association alters the rounding error; pairwise summation can preserve terms that sequential accumulation loses.
  - 先修 [rounding_modes](../../cuda/numeric/rounding_modes.cu), [block_reduction](../reduction/block_reduction.cu)
- [ ] [Shared Gaussian elimination with partial pivoting](gaussian_pivot.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.gaussian_pivot -->
  - A lane selects and swaps the largest-magnitude pivot row; remaining lanes eliminate their rows between block-wide barriers.
  - 先修 [block_reduction](../reduction/block_reduction.cu), [double_precision](../../cuda/numeric/double_precision.cu)
- [ ] [SiLU gate and multiply](silu_gate.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.silu_gate -->
  - SiLU of the gate is multiplied by the independent up activation before output quantization.
  - 先修 [ex2_approx](../../ptx/numeric/ex2_approx.cu)
- [ ] [Sigmoid, ReLU and softplus](activation_functions.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.activation_functions -->
  - A shared exponential/log implementation computes three nonlinear activations.
  - 先修 [ex2_approx](../../ptx/numeric/ex2_approx.cu), [lg2_approx](../../ptx/numeric/lg2_approx.cu)
- [ ] [NeoX rotary position embedding](rope_neox.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.rope_neox -->
  - Pairs from opposite halves of a head rotate by the same position-dependent sine and cosine.
  - 先修 [cosf](../../cuda/numeric/cosf.cu), [sinf](../../cuda/numeric/sinf.cu)
- [ ] [RMSNorm followed by RoPE](rope_rmsnorm.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.rope_rmsnorm -->
  - One warp normalizes both NeoX halves together and applies a rotation without materializing the intermediate.
  - 先修 [rope_neox](rope_neox.cu), [rmsnorm](../reduction/rmsnorm.cu)
- [ ] [Sign-sensitive repetition penalty](repetition_penalty.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.repetition_penalty -->
  - A bit-mask selects logits; positive repeated logits are divided while negative repeated logits are multiplied before temperature scaling.
  - 先修 [atomic_or](../../cuda/memory/atomic_or.cu)
- [ ] [Guarded Gumbel transform](gumbel_noise.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.gumbel_noise -->
  - Clamping the inner logarithm at a positive epsilon produces finite noise even at a uniform sample of one.
  - 先修 [lg2_approx](../../ptx/numeric/lg2_approx.cu)
- [ ] [BF16 ordered radix threshold](bf16_ordered_threshold.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.bf16_ordered_threshold -->
  - BF16 bits can be ordered monotonically and scanned to identify a threshold independently of FP32 representation.
  - 先修 [ordered_float_key](../sorting/ordered_float_key.cu), [low_precision_bitcast](../../cuda/numeric/low_precision_bitcast.cu)
- [ ] [Fast constant division and modulo](fast_divmod.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.fast_divmod -->
  - Multiply-high with a precomputed reciprocal maps a linear work index to quotient and remainder.
  - 先修 [umulhi](../../cuda/numeric/umulhi.cu)
