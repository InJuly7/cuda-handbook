# Ampere / SM80 / combination / reduction

已学习 5 / 12

- [x] [Shared-memory reduction tree](block_reduction.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.reduction.block_reduction -->
  - A balanced tree reduces 64 inputs with adjacent-lane active groups and shared synchronization between levels.
  - 先修 [syncthreads](../../cuda/synchronization/syncthreads.cu), [thread_private](../../cuda/memory/thread_private.cu)
- [x] [Hierarchical coarsened reduction](coarsened_reduction.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.reduction.coarsened_reduction -->
  - Each lane sums a strided subset in registers; each block reduces once and contributes one atomic addition.
  - 先修 [block_reduction](block_reduction.cu), [grid_stride](../execution/grid_stride.cu), [atomic_add](../../cuda/memory/atomic_add.cu)
- [ ] [Warp RMS normalization](rmsnorm.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.rmsnorm -->
  - Reduce sum of squares across the warp, then apply per-element scale weights.
  - 先修 [warp_reduce](../warp/warp_reduce.cu), [rsqrtf](../../cuda/numeric/rsqrtf.cu)
- [x] [Multi-warp RMS normalization](multiwarp_rmsnorm.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.reduction.multiwarp_rmsnorm -->
  - Warp reductions spill only a sum per warp to shared memory before normalization.
  - 先修 [rmsnorm](rmsnorm.cu), [block_reduction](block_reduction.cu)
- [x] [Stable warp softmax](stable_softmax.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.reduction.stable_softmax -->
  - Subtract the row maximum before exponentiation and reduce the denominator over the same warp.
  - 先修 [warp_reduce](../warp/warp_reduce.cu), [ex2_approx](../../ptx/numeric/ex2_approx.cu)
- [x] [Merge split softmax statistics](softmax_merge_stats.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.reduction.softmax_merge_stats -->
  - Each segment has a local maximum and exponential sum; rebasing all sums to the global maximum yields the full-row denominator.
  - 先修 [stable_softmax](stable_softmax.cu)
- [ ] [Gumbel-max token selection](gumbel_argmax.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.gumbel_argmax -->
  - Add a deterministic Gumbel perturbation to each logit and reduce the winning score and token index stably.
  - 先修 [gumbel_noise](../numeric/gumbel_noise.cu), [warp_reduce](../warp/warp_reduce.cu)
- [ ] [Merge split hidden-dimension norm](split_hidden_norm.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.split_hidden_norm -->
  - One projection split per warp produces a norm contribution; their sums normalize the entire vector.
  - 先修 [multiwarp_rmsnorm](multiwarp_rmsnorm.cu)
- [ ] [Two-shot logical-rank allreduce](two_shot_allreduce.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.two_shot_allreduce -->
  - Reduce-scatter assigns distinct result partitions to logical ranks; allgather reconstructs the same full vector for each rank.
  - 先修 [block_reduction](block_reduction.cu)
- [ ] [Reduce, residual add and RMSNorm](allreduce_residual_rmsnorm.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.allreduce_residual_rmsnorm -->
  - A reduced activation and residual feed one row norm in registers and the weighted result is stored once.
  - 先修 [two_shot_allreduce](two_shot_allreduce.cu), [rmsnorm](rmsnorm.cu)
- [ ] [STEM max-downsampled V norm](stem_v_norm_down.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.stem_v_norm_down -->
  - One warp computes L2 norm per row then reduces the maximum norm across a sample group.
  - 先修 [rmsnorm](rmsnorm.cu)
- [ ] [STEM value-norm bias normalization](stem_vbias_normalize.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.stem_vbias_normalize -->
  - Log norm values are globally standardized, rectified, scaled and averaged over local blocks.
  - 先修 [stem_v_norm_down](stem_v_norm_down.cu), [subwarp_reduce](../warp/subwarp_reduce.cu)
