# Ampere / SM80 / ptx / execution

已学习 1 / 1

- [x] [PTX lane index](laneid.cu) - `sm_80` 12-21 10:56 <!-- lesson: sm80.ptx.execution.laneid -->
  - The laneid special register identifies each lane within a warp; two warps in the same 64-thread block each report lane IDs 0 through 31.
  - 先修 [warp_size](../../cuda/execution/warp_size.cu)
