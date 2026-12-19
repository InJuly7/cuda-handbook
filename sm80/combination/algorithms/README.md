# Ampere / SM80 / combination / algorithms

已学习 0 / 4

- [ ] [Hoist reusable work across kernels](loop_fission.cu) · `sm_80`  <!-- lesson: sm80.combination.algorithms.loop_fission -->
  - Precompute a term independent of the output index in a first kernel, then reuse it from many outputs in a second kernel.
  - 先修 [cosf](../../cuda/numeric/cosf.cu), [thread_private](../../cuda/memory/thread_private.cu), [device_synchronize](../../cuda/runtime/device_synchronize.cu)
- [ ] [Scatter versus gather](scatter_gather.cu) · `sm_80`  <!-- lesson: sm80.combination.algorithms.scatter_gather -->
  - Input-centric scatter uses atomics for overlapping outputs; output-centric gather accumulates privately. Both compute the same weighted neighborhood.
  - 先修 [atomic_add](../../cuda/memory/atomic_add.cu), [convolution_direct](../image/convolution_direct.cu)
- [ ] [Cutoff neighborhood binning](cutoff_binning.cu) · `sm_80`  <!-- lesson: sm80.combination.algorithms.cutoff_binning -->
  - Sorted spatial bins make only nearby candidate points available to a gather; an explicit cutoff matches brute-force output.
  - 先修 [scatter_gather](scatter_gather.cu), [spmv_csr](../sparse/spmv_csr.cu)
- [ ] [Four-way spatial partition](quadrant_partition.cu) · `sm_80`  <!-- lesson: sm80.combination.algorithms.quadrant_partition -->
  - A block counts points in four quadrants, scans counts into offsets, then atomically scatters points into disjoint contiguous child ranges.
  - 先修 [histogram_private](../histogram/histogram_private.cu), [scan_exclusive](../scan/scan_exclusive.cu), [float2_vector](../../cuda/numeric/float2_vector.cu), [scatter_gather](scatter_gather.cu)
