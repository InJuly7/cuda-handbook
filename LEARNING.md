# 学习进度

已学习 0 / 102

<details><summary>Ampere / SM80 (0 / 79)</summary>

<details><summary>cuda/runtime (0 / 11)</summary>

- [ ] [Device allocation and free](sm80/cuda/runtime/malloc.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.malloc -->
- [ ] [Host and device copies](sm80/cuda/runtime/memcpy.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.memcpy -->
- [ ] [Byte initialization](sm80/cuda/runtime/memset.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.memset -->
- [ ] [Device selection](sm80/cuda/runtime/get_device.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.get_device -->
- [ ] [Runtime error state](sm80/cuda/runtime/last_error.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.last_error -->
- [ ] [Device synchronization](sm80/cuda/runtime/device_synchronize.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.device_synchronize -->
- [ ] [Device properties](sm80/cuda/runtime/device_properties.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.device_properties -->
- [ ] [Stream lifecycle and synchronization](sm80/cuda/runtime/stream.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.stream -->
- [ ] [CUDA event timing](sm80/cuda/runtime/event.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.event -->
- [ ] [Kernel function attributes](sm80/cuda/runtime/function_attributes.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.function_attributes -->
- [ ] [Active blocks per multiprocessor](sm80/cuda/runtime/occupancy.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.occupancy -->

</details>

<details><summary>cuda/execution (0 / 6)</summary>

- [ ] [Thread and block indices](sm80/cuda/execution/thread_index.cu) · `sm_80`  <!-- lesson: sm80.cuda.execution.thread_index -->
- [ ] [Grid dimensions](sm80/cuda/execution/grid_dim.cu) · `sm_80`  <!-- lesson: sm80.cuda.execution.grid_dim -->
- [ ] [Warp size](sm80/cuda/execution/warp_size.cu) · `sm_80`  <!-- lesson: sm80.cuda.execution.warp_size -->
- [ ] [Kernel launch bounds](sm80/cuda/execution/launch_bounds.cu) · `sm_80`  <!-- lesson: sm80.cuda.execution.launch_bounds -->
- [ ] [Device inline function](sm80/cuda/execution/forceinline.cu) · `sm_80`  <!-- lesson: sm80.cuda.execution.forceinline -->
- [ ] [Host/device/kernel function qualifiers](sm80/cuda/execution/function_qualifiers.cu) · `sm_80`  <!-- lesson: sm80.cuda.execution.function_qualifiers -->

</details>

<details><summary>cuda/memory (0 / 11)</summary>

- [ ] [Shared memory](sm80/cuda/memory/shared_memory.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.shared_memory -->
- [ ] [Dynamic shared memory](sm80/cuda/memory/dynamic_shared.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.dynamic_shared -->
- [ ] [Shared address conversion](sm80/cuda/memory/cvta_generic_to_shared.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.cvta_generic_to_shared -->
- [ ] [atomicAdd](sm80/cuda/memory/atomic_add.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_add -->
- [ ] [atomicMax](sm80/cuda/memory/atomic_max.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_max -->
- [ ] [atomicMin](sm80/cuda/memory/atomic_min.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_min -->
- [ ] [atomicCAS](sm80/cuda/memory/atomic_cas.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_cas -->
- [ ] [atomicExch](sm80/cuda/memory/atomic_exch.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_exch -->
- [ ] [CUDA data alignment](sm80/cuda/memory/alignment.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.alignment -->
- [ ] [Vectorized memory access](sm80/cuda/memory/vector_load.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.vector_load -->
- [ ] [Restrict-qualified pointers](sm80/cuda/memory/restrict_pointer.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.restrict_pointer -->

</details>

<details><summary>cuda/synchronization (0 / 3)</summary>

- [ ] [Block synchronization](sm80/cuda/synchronization/syncthreads.cu) · `sm_80`  <!-- lesson: sm80.cuda.synchronization.syncthreads -->
- [ ] [Warp synchronization](sm80/cuda/synchronization/syncwarp.cu) · `sm_80`  <!-- lesson: sm80.cuda.synchronization.syncwarp -->
- [ ] [Device fence with atomic publication](sm80/cuda/synchronization/threadfence.cu) · `sm_80`  <!-- lesson: sm80.cuda.synchronization.threadfence -->

</details>

<details><summary>cuda/warp (0 / 9)</summary>

- [ ] [Active warp lanes](sm80/cuda/warp/active_mask.cu) · `sm_80`  <!-- lesson: sm80.cuda.warp.active_mask -->
- [ ] [shfl sync](sm80/cuda/warp/shfl_sync.cu) · `sm_80`  <!-- lesson: sm80.cuda.warp.shfl_sync -->
- [ ] [shfl xor sync](sm80/cuda/warp/shfl_xor_sync.cu) · `sm_80`  <!-- lesson: sm80.cuda.warp.shfl_xor_sync -->
- [ ] [shfl up sync](sm80/cuda/warp/shfl_up_sync.cu) · `sm_80`  <!-- lesson: sm80.cuda.warp.shfl_up_sync -->
- [ ] [shfl down sync](sm80/cuda/warp/shfl_down_sync.cu) · `sm_80`  <!-- lesson: sm80.cuda.warp.shfl_down_sync -->
- [ ] [ballot sync](sm80/cuda/warp/ballot_sync.cu) · `sm_80`  <!-- lesson: sm80.cuda.warp.ballot_sync -->
- [ ] [any sync](sm80/cuda/warp/any_sync.cu) · `sm_80`  <!-- lesson: sm80.cuda.warp.any_sync -->
- [ ] [all sync](sm80/cuda/warp/all_sync.cu) · `sm_80`  <!-- lesson: sm80.cuda.warp.all_sync -->
- [ ] [reduce add sync](sm80/cuda/warp/reduce_add_sync.cu) · `sm_80`  <!-- lesson: sm80.cuda.warp.reduce_add_sync -->

</details>

<details><summary>cuda/numeric (0 / 22)</summary>

- [ ] [half conversion](sm80/cuda/numeric/half_conversion.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half_conversion -->
- [ ] [half2 conversion](sm80/cuda/numeric/half2_conversion.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half2_conversion -->
- [ ] [bfloat16 conversion](sm80/cuda/numeric/bfloat16_conversion.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.bfloat16_conversion -->
- [ ] [half to integer](sm80/cuda/numeric/half_to_integer.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half_to_integer -->
- [ ] [half add](sm80/cuda/numeric/half_add.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half_add -->
- [ ] [half sub](sm80/cuda/numeric/half_sub.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half_sub -->
- [ ] [half mul](sm80/cuda/numeric/half_mul.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half_mul -->
- [ ] [half div](sm80/cuda/numeric/half_div.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half_div -->
- [ ] [half neg](sm80/cuda/numeric/half_neg.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half_neg -->
- [ ] [half fma](sm80/cuda/numeric/half_fma.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half_fma -->
- [ ] [half max](sm80/cuda/numeric/half_max.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half_max -->
- [ ] [half min](sm80/cuda/numeric/half_min.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half_min -->
- [ ] [half compare](sm80/cuda/numeric/half_compare.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half_compare -->
- [ ] [half2 add](sm80/cuda/numeric/half2_add.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half2_add -->
- [ ] [half2 mul](sm80/cuda/numeric/half2_mul.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half2_mul -->
- [ ] [half2 max](sm80/cuda/numeric/half2_max.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.half2_max -->
- [ ] [fmaf rn](sm80/cuda/numeric/fmaf_rn.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.fmaf_rn -->
- [ ] [expf](sm80/cuda/numeric/expf.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.expf -->
- [ ] [frcp rn](sm80/cuda/numeric/frcp_rn.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.frcp_rn -->
- [ ] [fdividef](sm80/cuda/numeric/fdividef.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.fdividef -->
- [ ] [float to tf32](sm80/cuda/numeric/float_to_tf32.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.float_to_tf32 -->
- [ ] [Float integer bit interpretation](sm80/cuda/numeric/bitcast.cu) · `sm_80`  <!-- lesson: sm80.cuda.numeric.bitcast -->

</details>

<details><summary>ptx/execution (0 / 1)</summary>

- [ ] [PTX lane index](sm80/ptx/execution/laneid.cu) · `sm_80`  <!-- lesson: sm80.ptx.execution.laneid -->

</details>

<details><summary>ptx/numeric (0 / 1)</summary>

- [ ] [Bitwise register move](sm80/ptx/numeric/mov_b32.cu) · `sm_80`  <!-- lesson: sm80.ptx.numeric.mov_b32 -->

</details>

<details><summary>ptx/memory (0 / 4)</summary>

- [ ] [Global load](sm80/ptx/memory/ld_global.cu) · `sm_80`  <!-- lesson: sm80.ptx.memory.ld_global -->
- [ ] [Global store](sm80/ptx/memory/st_global.cu) · `sm_80`  <!-- lesson: sm80.ptx.memory.st_global -->
- [ ] [Shared load](sm80/ptx/memory/ld_shared.cu) · `sm_80`  <!-- lesson: sm80.ptx.memory.ld_shared -->
- [ ] [Shared store](sm80/ptx/memory/st_shared.cu) · `sm_80`  <!-- lesson: sm80.ptx.memory.st_shared -->

</details>

<details><summary>ptx/synchronization (0 / 3)</summary>

- [ ] [Named CTA barrier](sm80/ptx/synchronization/bar_sync.cu) · `sm_80`  <!-- lesson: sm80.ptx.synchronization.bar_sync -->
- [ ] [mbarrier arrival and state](sm80/ptx/synchronization/mbarrier_arrive.cu) · `sm_80`  <!-- lesson: sm80.ptx.synchronization.mbarrier_arrive -->
- [ ] [Split CTA named barrier](sm80/ptx/synchronization/bar_arrive.cu) · `sm_80`  <!-- lesson: sm80.ptx.synchronization.bar_arrive -->

</details>

<details><summary>ptx/async (0 / 2)</summary>

- [ ] [cp.async](sm80/ptx/async/cp_async.cu) · `sm_80`  <!-- lesson: sm80.ptx.async.cp_async -->
- [ ] [cp.async.cg](sm80/ptx/async/cp_async_cg.cu) · `sm_80`  <!-- lesson: sm80.ptx.async.cp_async_cg -->

</details>

<details><summary>ptx/matrix (0 / 4)</summary>

- [ ] [ldmatrix](sm80/ptx/matrix/ldmatrix.cu) · `sm_80`  <!-- lesson: sm80.ptx.matrix.ldmatrix -->
- [ ] [ldmatrix transpose](sm80/ptx/matrix/ldmatrix_trans.cu) · `sm_80`  <!-- lesson: sm80.ptx.matrix.ldmatrix_trans -->
- [ ] [mma.sync f32 accumulator](sm80/ptx/matrix/mma_sync_f32.cu) · `sm_80`  <!-- lesson: sm80.ptx.matrix.mma_sync_f32 -->
- [ ] [mma.sync f16 accumulator](sm80/ptx/matrix/mma_sync_f16.cu) · `sm_80`  <!-- lesson: sm80.ptx.matrix.mma_sync_f16 -->

</details>

<details><summary>combination/warp (0 / 1)</summary>

- [ ] [Warp shuffle reduction](sm80/combination/warp/warp_reduce.cu) · `sm_80`  <!-- lesson: sm80.combination.warp.warp_reduce -->

</details>

<details><summary>combination/memory (0 / 1)</summary>

- [ ] [Float maximum via CAS](sm80/combination/memory/atomic_max_float.cu) · `sm_80`  <!-- lesson: sm80.combination.memory.atomic_max_float -->

</details>

</details>

<details><summary>Hopper / SM90 (0 / 16)</summary>

<details><summary>ptx/synchronization (0 / 1)</summary>

- [ ] [mbarrier phase parity](sm90/ptx/synchronization/mbarrier_parity.cu) · `sm_90`  <!-- lesson: sm90.ptx.synchronization.mbarrier_parity -->

</details>

<details><summary>ptx/matrix (0 / 4)</summary>

- [ ] [stmatrix](sm90/ptx/matrix/stmatrix.cu) · `sm_90`  <!-- lesson: sm90.ptx.matrix.stmatrix -->
- [ ] [stmatrix transpose](sm90/ptx/matrix/stmatrix_trans.cu) · `sm_90`  <!-- lesson: sm90.ptx.matrix.stmatrix_trans -->
- [ ] [WGMMA shared/shared](sm90/ptx/matrix/wgmma_ss.cu) · `sm_90a`  <!-- lesson: sm90.ptx.matrix.wgmma_ss -->
- [ ] [WGMMA register/shared](sm90/ptx/matrix/wgmma_rs.cu) · `sm_90a`  <!-- lesson: sm90.ptx.matrix.wgmma_rs -->

</details>

<details><summary>cuda/numeric (0 / 3)</summary>

- [ ] [FP8 conversion](sm90/cuda/numeric/fp8_conversion.cu) · `sm_90`  <!-- lesson: sm90.cuda.numeric.fp8_conversion -->
- [ ] [FP8 raw conversion](sm90/cuda/numeric/fp8_raw_conversion.cu) · `sm_90`  <!-- lesson: sm90.cuda.numeric.fp8_raw_conversion -->
- [ ] [Packed FP8 conversion](sm90/cuda/numeric/fp8x2_conversion.cu) · `sm_90`  <!-- lesson: sm90.cuda.numeric.fp8x2_conversion -->

</details>

<details><summary>cuda/cluster (0 / 1)</summary>

- [ ] [Thread block cluster](sm90/cuda/cluster/cluster_group.cu) · `sm_90`  <!-- lesson: sm90.cuda.cluster.cluster_group -->

</details>

<details><summary>ptx/async (0 / 2)</summary>

- [ ] [Bulk global to shared copy](sm90/ptx/async/bulk_load.cu) · `sm_90`  <!-- lesson: sm90.ptx.async.bulk_load -->
- [ ] [Bulk shared to global copy](sm90/ptx/async/bulk_store.cu) · `sm_90`  <!-- lesson: sm90.ptx.async.bulk_store -->

</details>

<details><summary>cuda/tma (0 / 1)</summary>

- [ ] [Tensor map descriptor](sm90/cuda/tma/tensor_map.cu) · `sm_90`  <!-- lesson: sm90.cuda.tma.tensor_map -->

</details>

<details><summary>ptx/tma (0 / 2)</summary>

- [ ] [Tensor map load](sm90/ptx/tma/tma_load.cu) · `sm_90`  <!-- lesson: sm90.ptx.tma.tma_load -->
- [ ] [Tensor map store](sm90/ptx/tma/tma_store.cu) · `sm_90`  <!-- lesson: sm90.ptx.tma.tma_store -->

</details>

<details><summary>ptx/execution (0 / 1)</summary>

- [ ] [Warpgroup register budget](sm90/ptx/execution/setmaxnreg.cu) · `sm_90a`  <!-- lesson: sm90.ptx.execution.setmaxnreg -->

</details>

<details><summary>cuda/runtime (0 / 1)</summary>

- [ ] [Driver entry point lookup](sm90/cuda/runtime/driver_entry_point.cu) · `sm_90`  <!-- lesson: sm90.cuda.runtime.driver_entry_point -->

</details>

</details>

<details><summary>Blackwell (0 / 7)</summary>

<details><summary>ptx/numeric (0 / 1)</summary>

- [ ] [Packed FP4 conversion](blackwell/ptx/numeric/cvt_fp4.cu) · `sm_120a`  <!-- lesson: blackwell.ptx.numeric.cvt_fp4 -->

</details>

<details><summary>ptx/matrix (0 / 3)</summary>

- [ ] [SM120 block-scaled MMA](blackwell/ptx/matrix/mma_block_scaled.cu) · `sm_120a`  <!-- lesson: blackwell.ptx.matrix.mma_block_scaled -->
- [ ] [SM100 Tensor Core MMA](blackwell/ptx/matrix/tcgen05_mma.cu) · `sm_100a`  <!-- lesson: blackwell.ptx.matrix.tcgen05_mma -->
- [ ] [Sub-byte ldmatrix](blackwell/ptx/matrix/ldmatrix_fp4.cu) · `sm_120a`  <!-- lesson: blackwell.ptx.matrix.ldmatrix_fp4 -->

</details>

<details><summary>ptx/tensor_memory (0 / 3)</summary>

- [ ] [Tensor memory allocation](blackwell/ptx/tensor_memory/tmem_alloc.cu) · `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tmem_alloc -->
- [ ] [Tensor memory store/load](blackwell/ptx/tensor_memory/tmem_store_load.cu) · `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tmem_store_load -->
- [ ] [SM100 shared to tensor memory copy](blackwell/ptx/tensor_memory/tcgen05_copy.cu) · `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tcgen05_copy -->

</details>

</details>
