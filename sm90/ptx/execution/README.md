# Hopper / SM90 / ptx / execution

已学习 1 / 1

- [x] [Warpgroup register budget](setmaxnreg.cu) - `sm_90a` 12-26 01:10 <!-- lesson: sm90.ptx.execution.setmaxnreg -->
  - Two warpgroups transfer register budget: producer reduces its limit to 32 and consumer raises its limit to 192. A live 128-register array forces a sufficiently large initial register budget.
  - 先修 [wgmma_ss](../matrix/wgmma_ss.cu), [launch_bounds](../../../sm80/cuda/execution/launch_bounds.cu)
