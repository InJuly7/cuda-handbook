# Ampere / SM80 / combination / matrix

已学习 0 / 4

- [ ] [One thread per matrix output](matmul_naive.cu) · `sm_80`  <!-- lesson: sm80.combination.matrix.matmul_naive -->
  - Row-major offset arithmetic maps a thread to one dot product; non-square shapes are checked.
  - 先修 [dim3](../../cuda/execution/dim3.cu), [predicated_tail](../execution/predicated_tail.cu)
- [ ] [Shared-memory tiled matrix multiplication](matmul_tiled.cu) · `sm_80`  <!-- lesson: sm80.combination.matrix.matmul_tiled -->
  - Both operands are staged once per tile; all threads participate in barriers while invalid loads are zero filled.
  - 先修 [matmul_naive](matmul_naive.cu), [syncthreads](../../cuda/synchronization/syncthreads.cu)
- [ ] [Thread-coarsened matrix multiplication](matmul_coarsened.cu) · `sm_80`  <!-- lesson: sm80.combination.matrix.matmul_coarsened -->
  - Each thread keeps two accumulators for adjacent output tiles, reusing an A tile across both.
  - 先修 [matmul_tiled](matmul_tiled.cu), [thread_private](../../cuda/memory/thread_private.cu)
- [ ] [Convolution lowering to GEMM](im2col_gemm.cu) · `sm_80`  <!-- lesson: sm80.combination.matrix.im2col_gemm -->
  - Input patches are expanded into columns indexed by channel and filter coordinates; matrix multiplication reproduces direct convolution.
  - 先修 [cnn_forward](../image/cnn_forward.cu), [matmul_naive](matmul_naive.cu)
