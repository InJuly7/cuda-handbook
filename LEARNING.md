# 学习进度

已学习 0 / 210

<details><summary>Ampere / SM80 (0 / 187)</summary>

<details><summary>cuda/runtime (0 / 19)</summary>

- [ ] [Device allocation and free](sm80/cuda/runtime/malloc.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.malloc -->
- [ ] [Host and device copies](sm80/cuda/runtime/memcpy.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.memcpy -->
- [ ] [Byte initialization](sm80/cuda/runtime/memset.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.memset -->
- [ ] [Device selection](sm80/cuda/runtime/get_device.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.get_device -->
- [ ] [Runtime error state](sm80/cuda/runtime/last_error.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.last_error -->
- [ ] [Device synchronization](sm80/cuda/runtime/device_synchronize.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.device_synchronize -->
- [ ] [Device properties](sm80/cuda/runtime/device_properties.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.device_properties -->
- [ ] [Stream lifecycle and synchronization](sm80/cuda/runtime/stream.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.stream -->
- [ ] [CUDA event timing](sm80/cuda/runtime/event.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.event -->
- [ ] [Kernel function attributes](sm80/cuda/runtime/function_attributes.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.function_attributes -->
- [ ] [Active blocks per multiprocessor](sm80/cuda/runtime/occupancy.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.occupancy -->
- [ ] [Page-locked host allocation](sm80/cuda/runtime/pinned_host_alloc.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.pinned_host_alloc -->
- [ ] [Unified virtual addresses](sm80/cuda/runtime/unified_addressing.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.unified_addressing -->
- [ ] [Peer-access capability](sm80/cuda/runtime/peer_access_query.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.peer_access_query -->
- [ ] [Non-blocking stream](sm80/cuda/runtime/stream_flags.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.stream_flags -->
- [ ] [Cross-stream event dependency](sm80/cuda/runtime/stream_wait_event.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.stream_wait_event -->
- [ ] [Stream priorities](sm80/cuda/runtime/stream_priority.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.stream_priority -->
- [ ] [Device launch pool limit](sm80/cuda/runtime/pending_launch_limit.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.pending_launch_limit -->
- [ ] [Shared-memory occupancy limits](sm80/cuda/runtime/occupancy_shared.cu) - `sm_80`  <!-- lesson: sm80.cuda.runtime.occupancy_shared -->

</details>

<details><summary>cuda/execution (0 / 16)</summary>

- [ ] [Thread and block indices](sm80/cuda/execution/thread_index.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.thread_index -->
- [ ] [Grid dimensions](sm80/cuda/execution/grid_dim.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.grid_dim -->
- [ ] [Warp size](sm80/cuda/execution/warp_size.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.warp_size -->
- [ ] [Kernel launch bounds](sm80/cuda/execution/launch_bounds.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.launch_bounds -->
- [ ] [Device inline function](sm80/cuda/execution/forceinline.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.forceinline -->
- [ ] [Host/device/kernel function qualifiers](sm80/cuda/execution/function_qualifiers.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.function_qualifiers -->
- [ ] [Multidimensional launches](sm80/cuda/execution/dim3.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.dim3 -->
- [ ] [Device-side kernel launch](sm80/cuda/execution/device_launch.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.device_launch -->
- [ ] [CDP2 tail launch](sm80/cuda/execution/device_tail_launch.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.device_tail_launch -->
- [ ] [Independent device child streams](sm80/cuda/execution/device_fire_forget.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.device_fire_forget -->
- [ ] [Recursive device function](sm80/cuda/execution/device_recursion.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.device_recursion -->
- [ ] [Device printf](sm80/cuda/execution/device_printf.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.device_printf -->
- [ ] [CUDA extended lambda](sm80/cuda/execution/extended_lambda.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.extended_lambda -->
- [ ] [Device-created named stream](sm80/cuda/execution/device_named_stream.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.device_named_stream -->
- [ ] [Device C++ allocation and lifetime](sm80/cuda/execution/device_new_delete.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.device_new_delete -->
- [ ] [Device virtual dispatch](sm80/cuda/execution/device_virtual.cu) - `sm_80`  <!-- lesson: sm80.cuda.execution.device_virtual -->

</details>

<details><summary>cuda/memory (0 / 23)</summary>

- [ ] [Shared memory](sm80/cuda/memory/shared_memory.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.shared_memory -->
- [ ] [Dynamic shared memory](sm80/cuda/memory/dynamic_shared.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.dynamic_shared -->
- [ ] [Shared address conversion](sm80/cuda/memory/cvta_generic_to_shared.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.cvta_generic_to_shared -->
- [ ] [atomicAdd](sm80/cuda/memory/atomic_add.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_add -->
- [ ] [atomicMax](sm80/cuda/memory/atomic_max.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_max -->
- [ ] [atomicMin](sm80/cuda/memory/atomic_min.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_min -->
- [ ] [atomicCAS](sm80/cuda/memory/atomic_cas.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_cas -->
- [ ] [atomicExch](sm80/cuda/memory/atomic_exch.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_exch -->
- [ ] [CUDA data alignment](sm80/cuda/memory/alignment.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.alignment -->
- [ ] [Vectorized memory access](sm80/cuda/memory/vector_load.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.vector_load -->
- [ ] [Restrict-qualified pointers](sm80/cuda/memory/restrict_pointer.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.restrict_pointer -->
- [ ] [Automatic thread-private variables](sm80/cuda/memory/thread_private.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.thread_private -->
- [ ] [Device global symbol](sm80/cuda/memory/device_symbol.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.device_symbol -->
- [ ] [Constant memory](sm80/cuda/memory/constant_memory.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.constant_memory -->
- [ ] [Mapped host memory](sm80/cuda/memory/mapped_host_memory.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.mapped_host_memory -->
- [ ] [Managed memory](sm80/cuda/memory/managed_memory.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.managed_memory -->
- [ ] [Managed global symbol](sm80/cuda/memory/managed_symbol.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.managed_symbol -->
- [ ] [Reserve GPU virtual address space](sm80/cuda/memory/vmm_reserve.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.vmm_reserve -->
- [ ] [Create physical allocation handle](sm80/cuda/memory/vmm_physical.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.vmm_physical -->
- [ ] [Map physical memory into a virtual range](sm80/cuda/memory/vmm_mapping.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.vmm_mapping -->
- [ ] [Device heap allocation](sm80/cuda/memory/device_malloc.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.device_malloc -->
- [ ] [Double precision atomic sum](sm80/cuda/memory/atomic_add_double.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_add_double -->
- [ ] [Generic device address space](sm80/cuda/memory/generic_pointer.cu) - `sm_80`  <!-- lesson: sm80.cuda.memory.generic_pointer -->

</details>

<details><summary>cuda/synchronization (0 / 5)</summary>

- [ ] [Block synchronization](sm80/cuda/synchronization/syncthreads.cu) - `sm_80`  <!-- lesson: sm80.cuda.synchronization.syncthreads -->
- [ ] [Warp synchronization](sm80/cuda/synchronization/syncwarp.cu) - `sm_80`  <!-- lesson: sm80.cuda.synchronization.syncwarp -->
- [ ] [Device fence with atomic publication](sm80/cuda/synchronization/threadfence.cu) - `sm_80`  <!-- lesson: sm80.cuda.synchronization.threadfence -->
- [ ] [Cooperative thread block](sm80/cuda/synchronization/cooperative_block.cu) - `sm_80`  <!-- lesson: sm80.cuda.synchronization.cooperative_block -->
- [ ] [Cooperative grid synchronization](sm80/cuda/synchronization/cooperative_grid.cu) - `sm_80`  <!-- lesson: sm80.cuda.synchronization.cooperative_grid -->

</details>

<details><summary>cuda/warp (0 / 10)</summary>

- [ ] [Active warp lanes](sm80/cuda/warp/active_mask.cu) - `sm_80`  <!-- lesson: sm80.cuda.warp.active_mask -->
- [ ] [shfl sync](sm80/cuda/warp/shfl_sync.cu) - `sm_80`  <!-- lesson: sm80.cuda.warp.shfl_sync -->
- [ ] [shfl xor sync](sm80/cuda/warp/shfl_xor_sync.cu) - `sm_80`  <!-- lesson: sm80.cuda.warp.shfl_xor_sync -->
- [ ] [shfl up sync](sm80/cuda/warp/shfl_up_sync.cu) - `sm_80`  <!-- lesson: sm80.cuda.warp.shfl_up_sync -->
- [ ] [shfl down sync](sm80/cuda/warp/shfl_down_sync.cu) - `sm_80`  <!-- lesson: sm80.cuda.warp.shfl_down_sync -->
- [ ] [ballot sync](sm80/cuda/warp/ballot_sync.cu) - `sm_80`  <!-- lesson: sm80.cuda.warp.ballot_sync -->
- [ ] [any sync](sm80/cuda/warp/any_sync.cu) - `sm_80`  <!-- lesson: sm80.cuda.warp.any_sync -->
- [ ] [all sync](sm80/cuda/warp/all_sync.cu) - `sm_80`  <!-- lesson: sm80.cuda.warp.all_sync -->
- [ ] [reduce add sync](sm80/cuda/warp/reduce_add_sync.cu) - `sm_80`  <!-- lesson: sm80.cuda.warp.reduce_add_sync -->
- [ ] [Cooperative tile partition](sm80/cuda/warp/tiled_partition.cu) - `sm_80`  <!-- lesson: sm80.cuda.warp.tiled_partition -->

</details>

<details><summary>cuda/numeric (0 / 32)</summary>

- [ ] [half conversion](sm80/cuda/numeric/half_conversion.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half_conversion -->
- [ ] [half2 conversion](sm80/cuda/numeric/half2_conversion.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half2_conversion -->
- [ ] [bfloat16 conversion](sm80/cuda/numeric/bfloat16_conversion.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.bfloat16_conversion -->
- [ ] [half to integer](sm80/cuda/numeric/half_to_integer.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half_to_integer -->
- [ ] [half add](sm80/cuda/numeric/half_add.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half_add -->
- [ ] [half sub](sm80/cuda/numeric/half_sub.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half_sub -->
- [ ] [half mul](sm80/cuda/numeric/half_mul.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half_mul -->
- [ ] [half div](sm80/cuda/numeric/half_div.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half_div -->
- [ ] [half neg](sm80/cuda/numeric/half_neg.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half_neg -->
- [ ] [half fma](sm80/cuda/numeric/half_fma.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half_fma -->
- [ ] [half max](sm80/cuda/numeric/half_max.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half_max -->
- [ ] [half min](sm80/cuda/numeric/half_min.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half_min -->
- [ ] [half compare](sm80/cuda/numeric/half_compare.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half_compare -->
- [ ] [half2 add](sm80/cuda/numeric/half2_add.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half2_add -->
- [ ] [half2 mul](sm80/cuda/numeric/half2_mul.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half2_mul -->
- [ ] [half2 max](sm80/cuda/numeric/half2_max.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.half2_max -->
- [ ] [fmaf rn](sm80/cuda/numeric/fmaf_rn.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.fmaf_rn -->
- [ ] [expf](sm80/cuda/numeric/expf.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.expf -->
- [ ] [frcp rn](sm80/cuda/numeric/frcp_rn.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.frcp_rn -->
- [ ] [fdividef](sm80/cuda/numeric/fdividef.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.fdividef -->
- [ ] [float to tf32](sm80/cuda/numeric/float_to_tf32.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.float_to_tf32 -->
- [ ] [Float integer bit interpretation](sm80/cuda/numeric/bitcast.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.bitcast -->
- [ ] [__sinf](sm80/cuda/numeric/sinf.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.sinf -->
- [ ] [__cosf](sm80/cuda/numeric/cosf.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.cosf -->
- [ ] [rsqrtf](sm80/cuda/numeric/rsqrtf.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.rsqrtf -->
- [ ] [sqrtf](sm80/cuda/numeric/sqrtf.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.sqrtf -->
- [ ] [Explicit addition rounding](sm80/cuda/numeric/rounding_modes.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.rounding_modes -->
- [ ] [Floating-point special values](sm80/cuda/numeric/ieee_special.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.ieee_special -->
- [ ] [Population count](sm80/cuda/numeric/popc.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.popc -->
- [ ] [Count leading zero bits](sm80/cuda/numeric/clz.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.clz -->
- [ ] [Two-component CUDA vector](sm80/cuda/numeric/float2_vector.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.float2_vector -->
- [ ] [Double precision and FP32 spacing](sm80/cuda/numeric/double_precision.cu) - `sm_80`  <!-- lesson: sm80.cuda.numeric.double_precision -->

</details>

<details><summary>ptx/execution (0 / 1)</summary>

- [ ] [PTX lane index](sm80/ptx/execution/laneid.cu) - `sm_80`  <!-- lesson: sm80.ptx.execution.laneid -->

</details>

<details><summary>ptx/numeric (0 / 1)</summary>

- [ ] [Bitwise register move](sm80/ptx/numeric/mov_b32.cu) - `sm_80`  <!-- lesson: sm80.ptx.numeric.mov_b32 -->

</details>

<details><summary>ptx/memory (0 / 4)</summary>

- [ ] [Global load](sm80/ptx/memory/ld_global.cu) - `sm_80`  <!-- lesson: sm80.ptx.memory.ld_global -->
- [ ] [Global store](sm80/ptx/memory/st_global.cu) - `sm_80`  <!-- lesson: sm80.ptx.memory.st_global -->
- [ ] [Shared load](sm80/ptx/memory/ld_shared.cu) - `sm_80`  <!-- lesson: sm80.ptx.memory.ld_shared -->
- [ ] [Shared store](sm80/ptx/memory/st_shared.cu) - `sm_80`  <!-- lesson: sm80.ptx.memory.st_shared -->

</details>

<details><summary>ptx/synchronization (0 / 3)</summary>

- [ ] [Named CTA barrier](sm80/ptx/synchronization/bar_sync.cu) - `sm_80`  <!-- lesson: sm80.ptx.synchronization.bar_sync -->
- [ ] [mbarrier arrival and state](sm80/ptx/synchronization/mbarrier_arrive.cu) - `sm_80`  <!-- lesson: sm80.ptx.synchronization.mbarrier_arrive -->
- [ ] [Split CTA named barrier](sm80/ptx/synchronization/bar_arrive.cu) - `sm_80`  <!-- lesson: sm80.ptx.synchronization.bar_arrive -->

</details>

<details><summary>ptx/async (0 / 2)</summary>

- [ ] [cp.async](sm80/ptx/async/cp_async.cu) - `sm_80`  <!-- lesson: sm80.ptx.async.cp_async -->
- [ ] [cp.async.cg](sm80/ptx/async/cp_async_cg.cu) - `sm_80`  <!-- lesson: sm80.ptx.async.cp_async_cg -->

</details>

<details><summary>ptx/matrix (0 / 4)</summary>

- [ ] [ldmatrix](sm80/ptx/matrix/ldmatrix.cu) - `sm_80`  <!-- lesson: sm80.ptx.matrix.ldmatrix -->
- [ ] [ldmatrix transpose](sm80/ptx/matrix/ldmatrix_trans.cu) - `sm_80`  <!-- lesson: sm80.ptx.matrix.ldmatrix_trans -->
- [ ] [mma.sync f32 accumulator](sm80/ptx/matrix/mma_sync_f32.cu) - `sm_80`  <!-- lesson: sm80.ptx.matrix.mma_sync_f32 -->
- [ ] [mma.sync f16 accumulator](sm80/ptx/matrix/mma_sync_f16.cu) - `sm_80`  <!-- lesson: sm80.ptx.matrix.mma_sync_f16 -->

</details>

<details><summary>combination/warp (0 / 3)</summary>

- [ ] [Warp shuffle reduction](sm80/combination/warp/warp_reduce.cu) - `sm_80`  <!-- lesson: sm80.combination.warp.warp_reduce -->
- [ ] [Divergent and converged warp branches](sm80/combination/warp/warp_divergence.cu) - `sm_80`  <!-- lesson: sm80.combination.warp.warp_divergence -->
- [ ] [Warp predicate compaction](sm80/combination/warp/warp_compaction.cu) - `sm_80`  <!-- lesson: sm80.combination.warp.warp_compaction -->

</details>

<details><summary>combination/memory (0 / 4)</summary>

- [ ] [Float maximum via CAS](sm80/combination/memory/atomic_max_float.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.atomic_max_float -->
- [ ] [Coalesced tiled transpose](sm80/combination/memory/transpose_tiled.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.transpose_tiled -->
- [ ] [Chunked constant-memory staging](sm80/combination/memory/constant_chunking.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.constant_chunking -->
- [ ] [Array of structures and structure of arrays](sm80/combination/memory/aos_soa.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.aos_soa -->

</details>

<details><summary>combination/execution (0 / 6)</summary>

- [ ] [Bounds checked launch](sm80/combination/execution/predicated_tail.cu) - `sm_80`  <!-- lesson: sm80.combination.execution.predicated_tail -->
- [ ] [Vector addition over a partial final block](sm80/combination/execution/vector_add.cu) - `sm_80`  <!-- lesson: sm80.combination.execution.vector_add -->
- [ ] [Grid-stride loop](sm80/combination/execution/grid_stride.cu) - `sm_80`  <!-- lesson: sm80.combination.execution.grid_stride -->
- [ ] [Linearization of multidimensional lanes](sm80/combination/execution/warp_linearization.cu) - `sm_80`  <!-- lesson: sm80.combination.execution.warp_linearization -->
- [ ] [Recursive device work decomposition](sm80/combination/execution/recursive_device_launch.cu) - `sm_80`  <!-- lesson: sm80.combination.execution.recursive_device_launch -->
- [ ] [Adaptive child grid sizes](sm80/combination/execution/adaptive_child_grid.cu) - `sm_80`  <!-- lesson: sm80.combination.execution.adaptive_child_grid -->

</details>

<details><summary>combination/image (0 / 9)</summary>

- [ ] [Independent pixel conversion](sm80/combination/image/grayscale.cu) - `sm_80`  <!-- lesson: sm80.combination.image.grayscale -->
- [ ] [Neighborhood average with boundary checks](sm80/combination/image/image_blur.cu) - `sm_80`  <!-- lesson: sm80.combination.image.image_blur -->
- [ ] [Direct convolution with zero padding](sm80/combination/image/convolution_direct.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_direct -->
- [ ] [convolution constant](sm80/combination/image/convolution_constant.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_constant -->
- [ ] [convolution halo](sm80/combination/image/convolution_halo.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_halo -->
- [ ] [convolution cached halo](sm80/combination/image/convolution_cached_halo.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_cached_halo -->
- [ ] [Batched multichannel convolution](sm80/combination/image/cnn_forward.cu) - `sm_80`  <!-- lesson: sm80.combination.image.cnn_forward -->
- [ ] [Pooling and activation](sm80/combination/image/pooling_activation.cu) - `sm_80`  <!-- lesson: sm80.combination.image.pooling_activation -->
- [ ] [Convolution input and filter gradients](sm80/combination/image/convolution_gradients.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_gradients -->

</details>

<details><summary>combination/matrix (0 / 4)</summary>

- [ ] [One thread per matrix output](sm80/combination/matrix/matmul_naive.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.matmul_naive -->
- [ ] [Shared-memory tiled matrix multiplication](sm80/combination/matrix/matmul_tiled.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.matmul_tiled -->
- [ ] [Thread-coarsened matrix multiplication](sm80/combination/matrix/matmul_coarsened.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.matmul_coarsened -->
- [ ] [Convolution lowering to GEMM](sm80/combination/matrix/im2col_gemm.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.im2col_gemm -->

</details>

<details><summary>combination/stencil (0 / 3)</summary>

- [ ] [Seven-point 3D stencil](sm80/combination/stencil/stencil_3d.cu) - `sm_80`  <!-- lesson: sm80.combination.stencil.stencil_3d -->
- [ ] [Shared-memory stencil plane](sm80/combination/stencil/stencil_shared_plane.cu) - `sm_80`  <!-- lesson: sm80.combination.stencil.stencil_shared_plane -->
- [ ] [Rolling stencil register tile](sm80/combination/stencil/stencil_register_rolling.cu) - `sm_80`  <!-- lesson: sm80.combination.stencil.stencil_register_rolling -->

</details>

<details><summary>combination/histogram (0 / 3)</summary>

- [ ] [histogram global](sm80/combination/histogram/histogram_global.cu) - `sm_80`  <!-- lesson: sm80.combination.histogram.histogram_global -->
- [ ] [histogram private](sm80/combination/histogram/histogram_private.cu) - `sm_80`  <!-- lesson: sm80.combination.histogram.histogram_private -->
- [ ] [histogram aggregate](sm80/combination/histogram/histogram_aggregate.cu) - `sm_80`  <!-- lesson: sm80.combination.histogram.histogram_aggregate -->

</details>

<details><summary>combination/reduction (0 / 2)</summary>

- [ ] [Shared-memory reduction tree](sm80/combination/reduction/block_reduction.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.block_reduction -->
- [ ] [Hierarchical coarsened reduction](sm80/combination/reduction/coarsened_reduction.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.coarsened_reduction -->

</details>

<details><summary>combination/scan (0 / 7)</summary>

- [ ] [Kogge-Stone inclusive scan](sm80/combination/scan/kogge_stone.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.kogge_stone -->
- [ ] [Brent-Kung work-efficient inclusive scan](sm80/combination/scan/brent_kung.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.brent_kung -->
- [ ] [Inclusive to exclusive prefix scan](sm80/combination/scan/scan_exclusive.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.scan_exclusive -->
- [ ] [Three-phase coarsened scan](sm80/combination/scan/scan_coarsened.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.scan_coarsened -->
- [ ] [Multi-block hierarchical prefix scan](sm80/combination/scan/scan_hierarchical.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.scan_hierarchical -->
- [ ] [Single-launch cooperative scan](sm80/combination/scan/scan_cooperative.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.scan_cooperative -->
- [ ] [Adjacent-block single-pass scan](sm80/combination/scan/scan_adjacent.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.scan_adjacent -->

</details>

<details><summary>combination/sorting (0 / 8)</summary>

- [ ] [Stable parallel merge using co-rank](sm80/combination/sorting/merge_corank.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.merge_corank -->
- [ ] [Tiled shared-memory merge](sm80/combination/sorting/merge_tiled.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.merge_tiled -->
- [ ] [Circular shared-memory merge buffers](sm80/combination/sorting/merge_ring_buffer.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.merge_ring_buffer -->
- [ ] [Stable radix bit partition](sm80/combination/sorting/radix_partition.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.radix_partition -->
- [ ] [Stable two-bit radix sort](sm80/combination/sorting/radix_sort.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.radix_sort -->
- [ ] [Parallel bottom-up merge sort](sm80/combination/sorting/merge_sort.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.merge_sort -->
- [ ] [Circular merge with retained inputs](sm80/combination/sorting/merge_ring_refill.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.merge_ring_refill -->
- [ ] [Two records per lane in radix sort](sm80/combination/sorting/radix_coarsened.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.radix_coarsened -->

</details>

<details><summary>combination/sparse (0 / 5)</summary>

- [ ] [COO sparse matrix-vector multiply](sm80/combination/sparse/spmv_coo.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_coo -->
- [ ] [CSR sparse matrix-vector multiply](sm80/combination/sparse/spmv_csr.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_csr -->
- [ ] [ELL sparse matrix-vector multiply](sm80/combination/sparse/spmv_ell.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_ell -->
- [ ] [Hybrid ELL-COO sparse multiply](sm80/combination/sparse/spmv_hybrid.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_hybrid -->
- [ ] [Jagged diagonal sparse multiply](sm80/combination/sparse/spmv_jds.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_jds -->

</details>

<details><summary>combination/graph (0 / 5)</summary>

- [ ] [BFS vertex push](sm80/combination/graph/bfs_vertex_push.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_vertex_push -->
- [ ] [BFS vertex pull](sm80/combination/graph/bfs_vertex_pull.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_vertex_pull -->
- [ ] [BFS edge](sm80/combination/graph/bfs_edge.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_edge -->
- [ ] [BFS frontier compaction](sm80/combination/graph/bfs_frontier.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_frontier -->
- [ ] [BFS shared frontier privatization](sm80/combination/graph/bfs_private_frontier.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_private_frontier -->

</details>

<details><summary>combination/algorithms (0 / 4)</summary>

- [ ] [Hoist reusable work across kernels](sm80/combination/algorithms/loop_fission.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.loop_fission -->
- [ ] [Scatter versus gather](sm80/combination/algorithms/scatter_gather.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.scatter_gather -->
- [ ] [Cutoff neighborhood binning](sm80/combination/algorithms/cutoff_binning.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.cutoff_binning -->
- [ ] [Four-way spatial partition](sm80/combination/algorithms/quadrant_partition.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.quadrant_partition -->

</details>

<details><summary>combination/async (0 / 1)</summary>

- [ ] [Double-buffered CUDA streams](sm80/combination/async/stream_pipeline.cu) - `sm_80`  <!-- lesson: sm80.combination.async.stream_pipeline -->

</details>

<details><summary>combination/numeric (0 / 3)</summary>

- [ ] [Fused versus separately rounded operations](sm80/combination/numeric/fma_rounding.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.fma_rounding -->
- [ ] [Floating-point addition order](sm80/combination/numeric/fp_order.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.fp_order -->
- [ ] [Shared Gaussian elimination with partial pivoting](sm80/combination/numeric/gaussian_pivot.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.gaussian_pivot -->

</details>

</details>

<details><summary>Hopper / SM90 (0 / 16)</summary>

<details><summary>ptx/synchronization (0 / 1)</summary>

- [ ] [mbarrier phase parity](sm90/ptx/synchronization/mbarrier_parity.cu) - `sm_90`  <!-- lesson: sm90.ptx.synchronization.mbarrier_parity -->

</details>

<details><summary>ptx/matrix (0 / 4)</summary>

- [ ] [stmatrix](sm90/ptx/matrix/stmatrix.cu) - `sm_90`  <!-- lesson: sm90.ptx.matrix.stmatrix -->
- [ ] [stmatrix transpose](sm90/ptx/matrix/stmatrix_trans.cu) - `sm_90`  <!-- lesson: sm90.ptx.matrix.stmatrix_trans -->
- [ ] [WGMMA shared/shared](sm90/ptx/matrix/wgmma_ss.cu) - `sm_90a`  <!-- lesson: sm90.ptx.matrix.wgmma_ss -->
- [ ] [WGMMA register/shared](sm90/ptx/matrix/wgmma_rs.cu) - `sm_90a`  <!-- lesson: sm90.ptx.matrix.wgmma_rs -->

</details>

<details><summary>cuda/numeric (0 / 3)</summary>

- [ ] [FP8 conversion](sm90/cuda/numeric/fp8_conversion.cu) - `sm_90`  <!-- lesson: sm90.cuda.numeric.fp8_conversion -->
- [ ] [FP8 raw conversion](sm90/cuda/numeric/fp8_raw_conversion.cu) - `sm_90`  <!-- lesson: sm90.cuda.numeric.fp8_raw_conversion -->
- [ ] [Packed FP8 conversion](sm90/cuda/numeric/fp8x2_conversion.cu) - `sm_90`  <!-- lesson: sm90.cuda.numeric.fp8x2_conversion -->

</details>

<details><summary>cuda/cluster (0 / 1)</summary>

- [ ] [Thread block cluster](sm90/cuda/cluster/cluster_group.cu) - `sm_90`  <!-- lesson: sm90.cuda.cluster.cluster_group -->

</details>

<details><summary>ptx/async (0 / 2)</summary>

- [ ] [Bulk global to shared copy](sm90/ptx/async/bulk_load.cu) - `sm_90`  <!-- lesson: sm90.ptx.async.bulk_load -->
- [ ] [Bulk shared to global copy](sm90/ptx/async/bulk_store.cu) - `sm_90`  <!-- lesson: sm90.ptx.async.bulk_store -->

</details>

<details><summary>cuda/tma (0 / 1)</summary>

- [ ] [Tensor map descriptor](sm90/cuda/tma/tensor_map.cu) - `sm_90`  <!-- lesson: sm90.cuda.tma.tensor_map -->

</details>

<details><summary>ptx/tma (0 / 2)</summary>

- [ ] [Tensor map load](sm90/ptx/tma/tma_load.cu) - `sm_90`  <!-- lesson: sm90.ptx.tma.tma_load -->
- [ ] [Tensor map store](sm90/ptx/tma/tma_store.cu) - `sm_90`  <!-- lesson: sm90.ptx.tma.tma_store -->

</details>

<details><summary>ptx/execution (0 / 1)</summary>

- [ ] [Warpgroup register budget](sm90/ptx/execution/setmaxnreg.cu) - `sm_90a`  <!-- lesson: sm90.ptx.execution.setmaxnreg -->

</details>

<details><summary>cuda/runtime (0 / 1)</summary>

- [ ] [Driver entry point lookup](sm90/cuda/runtime/driver_entry_point.cu) - `sm_90`  <!-- lesson: sm90.cuda.runtime.driver_entry_point -->

</details>

</details>

<details><summary>Blackwell (0 / 7)</summary>

<details><summary>ptx/numeric (0 / 1)</summary>

- [ ] [Packed FP4 conversion](blackwell/ptx/numeric/cvt_fp4.cu) - `sm_120a`  <!-- lesson: blackwell.ptx.numeric.cvt_fp4 -->

</details>

<details><summary>ptx/matrix (0 / 3)</summary>

- [ ] [SM120 block-scaled MMA](blackwell/ptx/matrix/mma_block_scaled.cu) - `sm_120a`  <!-- lesson: blackwell.ptx.matrix.mma_block_scaled -->
- [ ] [SM100 Tensor Core MMA](blackwell/ptx/matrix/tcgen05_mma.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.matrix.tcgen05_mma -->
- [ ] [Sub-byte ldmatrix](blackwell/ptx/matrix/ldmatrix_fp4.cu) - `sm_120a`  <!-- lesson: blackwell.ptx.matrix.ldmatrix_fp4 -->

</details>

<details><summary>ptx/tensor_memory (0 / 3)</summary>

- [ ] [Tensor memory allocation](blackwell/ptx/tensor_memory/tmem_alloc.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tmem_alloc -->
- [ ] [Tensor memory store/load](blackwell/ptx/tensor_memory/tmem_store_load.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tmem_store_load -->
- [ ] [SM100 shared to tensor memory copy](blackwell/ptx/tensor_memory/tcgen05_copy.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tcgen05_copy -->

</details>

</details>
