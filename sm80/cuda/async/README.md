# Ampere / SM80 / cuda / async

已学习 1 / 1

- [x] [CUDA pipeline intrinsics](pipeline_intrinsics.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.async.pipeline_intrinsics -->
  - Commit groups multiple asynchronous copies into a batch, and wait_prior selectively waits for committed batches.
  - 先修 [cp_async](../../ptx/async/cp_async.cu)
