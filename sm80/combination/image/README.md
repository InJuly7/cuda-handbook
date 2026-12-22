# Ampere / SM80 / combination / image

已学习 2 / 9

- [x] [Independent pixel conversion](grayscale.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.combination.image.grayscale -->
  - Channels are combined independently per pixel; two-dimensional indexing maps each valid pixel once.
  - 先修 [dim3](../../cuda/execution/dim3.cu), [predicated_tail](../execution/predicated_tail.cu)
- [x] [Neighborhood average with boundary checks](image_blur.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.combination.image.image_blur -->
  - Every valid neighboring pixel contributes; borders divide by the number of present neighbors.
  - 先修 [grayscale](grayscale.cu)
- [ ] [Direct convolution with zero padding](convolution_direct.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_direct -->
  - Each output applies a filter to its neighbors; out-of-range samples contribute zero.
  - 先修 [image_blur](image_blur.cu), [thread_private](../../cuda/memory/thread_private.cu)
- [ ] [convolution constant](convolution_constant.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_constant -->
  - One constant filter is shared by all lanes while each lane accumulates an independent window.
  - 先修 [convolution_direct](convolution_direct.cu), [constant_memory](../../cuda/memory/constant_memory.cu), [syncthreads](../../cuda/synchronization/syncthreads.cu)
- [ ] [convolution halo](convolution_halo.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_halo -->
  - Shared tile includes two halo entries; no thread leaves before the tile barrier.
  - 先修 [convolution_direct](convolution_direct.cu), [constant_memory](../../cuda/memory/constant_memory.cu), [syncthreads](../../cuda/synchronization/syncthreads.cu)
- [ ] [convolution cached halo](convolution_cached_halo.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_cached_halo -->
  - Interior samples use shared memory; halo samples outside the block tile use global memory.
  - 先修 [convolution_direct](convolution_direct.cu), [constant_memory](../../cuda/memory/constant_memory.cu), [syncthreads](../../cuda/synchronization/syncthreads.cu)
- [ ] [Batched multichannel convolution](cnn_forward.cu) - `sm_80`  <!-- lesson: sm80.combination.image.cnn_forward -->
  - Grid coordinates cover output pixels, channels and batches; each thread accumulates over input channels and filter positions.
  - 先修 [convolution_direct](convolution_direct.cu), [dim3](../../cuda/execution/dim3.cu)
- [ ] [Pooling and activation](pooling_activation.cu) - `sm_80`  <!-- lesson: sm80.combination.image.pooling_activation -->
  - Nonoverlapping 2x2 average pooling followed by a pointwise ReLU maps each region to a single output.
  - 先修 [image_blur](image_blur.cu)
- [ ] [Convolution input and filter gradients](convolution_gradients.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_gradients -->
  - Each output derivative scatters contributions to both input and filter gradients; atomics accumulate overlapping windows.
  - 先修 [convolution_direct](convolution_direct.cu), [atomic_add](../../cuda/memory/atomic_add.cu)
