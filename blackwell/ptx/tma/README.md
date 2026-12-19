# Blackwell / ptx / tma

已学习 0 / 1

- [ ] [CTA-pair TMA load](tma_2cta_load.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.tma.tma_2cta_load -->
  - Two CTA-local tensor loads use the leader CTA barrier to track their combined transaction byte count.
  - 先修 [tma_load](../../../sm90/ptx/tma/tma_load.cu), [cluster_barrier_tx](../../../sm90/ptx/synchronization/cluster_barrier_tx.cu)
