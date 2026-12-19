# Blackwell / ptx / execution

已学习 0 / 2

- [ ] [Cluster launch cancellation](cluster_launch_control.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.execution.cluster_launch_control -->
  - Each original or successfully canceled CTA id is processed exactly once; a failed cancellation terminates the worker.
  - 先修 [mbarrier_parity](../../../sm90/ptx/synchronization/mbarrier_parity.cu), [persistent_work_queue](../../../sm80/combination/execution/persistent_work_queue.cu)
- [ ] [Multicast cluster launch cancellation](cluster_launch_multicast.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.execution.cluster_launch_multicast -->
  - Both CTAs in a pair receive the same cancellation response, cooperatively claim a new pair and process every logical CTA once.
  - 先修 [cluster_launch_control](cluster_launch_control.cu), [cluster_barrier_remote](../../../sm90/ptx/synchronization/cluster_barrier_remote.cu)
