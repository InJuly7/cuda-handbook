# Hopper / SM90 / ptx / memory

已学习 2 / 2

- [x] [Vector BF16x2 reduction store](red_bf16_vector.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.memory.red_bf16_vector -->
  - A single no-return vector atomic adds eight BF16 values; two lanes contribute without lost updates.
  - 先修 [atomic_add](../../../sm80/cuda/memory/atomic_add.cu), [bfloat162_conversion](../../../sm80/cuda/numeric/bfloat162_conversion.cu)
- [x] [NVLink multicast load-reduce and store](multimem_allreduce.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.ptx.memory.multimem_allreduce -->
  - Two multicast-bound physical allocations are reduced by a vector BF16x2 load and updated on both GPUs by multimem stores.
  - 先修 [vmm_shareable_handle](../../../sm80/cuda/memory/vmm_shareable_handle.cu), [red_bf16_vector](red_bf16_vector.cu)
