# Ampere / SM80 / combination / warp

已学习 0 / 1

- [ ] [Warp shuffle reduction](warp_reduce.cu) · `sm_80`  <!-- lesson: sm80.combination.warp.warp_reduce -->
  - XOR shuffle tree sums one value from each lane; all 32 lanes receive the same sum.
  - 先修 [shfl_xor_sync](../../cuda/warp/shfl_xor_sync.cu)
