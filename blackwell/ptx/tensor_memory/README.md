# Blackwell / ptx / tensor_memory

已学习 0 / 4

- [ ] [Tensor memory allocation](tmem_alloc.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tmem_alloc -->
  - One warp collectively reserves 32 tensor-memory columns, then relinquishes the allocation permit and releases storage.
  - 先修 [cvta_generic_to_shared](../../../sm80/cuda/memory/cvta_generic_to_shared.cu), [syncwarp](../../../sm80/cuda/synchronization/syncwarp.cu)
- [ ] [Tensor memory store/load](tmem_store_load.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tmem_store_load -->
  - Each of four warps owns 32 tensor-memory data paths; async stores and loads are explicitly waited on.
  - 先修 [tmem_alloc](tmem_alloc.cu)
- [ ] [SM100 shared to tensor memory copy](tcgen05_copy.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tcgen05_copy -->
  - A single thread copies 128 rows by 256 bits from shared memory into tensor memory; a transaction barrier precedes the warp loads.
  - 先修 [tcgen05_mma](../matrix/tcgen05_mma.cu)
- [ ] [Wide tensor-memory load shapes](tmem_wide_load.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tmem_wide_load -->
  - The 16x256b x2/x4 and 32x32b x8 load variants return different register counts from initialized tensor memory.
  - 先修 [tmem_store_load](tmem_store_load.cu)
