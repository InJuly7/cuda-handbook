# 学习进度

已学习 223 / 346

<details><summary>Ampere / SM80 (181 / 285)</summary>

<details><summary>cuda/runtime (20 / 20)</summary>

- [x] 001. [Device allocation and free](sm80/cuda/runtime/malloc.cu) - `sm_80` 12-20 16:16 <!-- lesson: sm80.cuda.runtime.malloc -->
- [x] 002. [Host and device copies](sm80/cuda/runtime/memcpy.cu) - `sm_80` 12-20 16:16 <!-- lesson: sm80.cuda.runtime.memcpy -->
- [x] 003. [Byte initialization](sm80/cuda/runtime/memset.cu) - `sm_80` 12-20 16:16 <!-- lesson: sm80.cuda.runtime.memset -->
- [x] 004. [Device selection](sm80/cuda/runtime/get_device.cu) - `sm_80` 12-20 16:16 <!-- lesson: sm80.cuda.runtime.get_device -->
- [x] 005. [Runtime error state](sm80/cuda/runtime/last_error.cu) - `sm_80` 12-20 17:11 <!-- lesson: sm80.cuda.runtime.last_error -->
- [x] 006. [Device synchronization](sm80/cuda/runtime/device_synchronize.cu) - `sm_80` 12-20 17:11 <!-- lesson: sm80.cuda.runtime.device_synchronize -->
- [x] 010. [Device properties](sm80/cuda/runtime/device_properties.cu) - `sm_80` 12-20 17:31 <!-- lesson: sm80.cuda.runtime.device_properties -->
- [x] 011. [Stream lifecycle and synchronization](sm80/cuda/runtime/stream.cu) - `sm_80` 12-20 17:31 <!-- lesson: sm80.cuda.runtime.stream -->
- [x] 012. [CUDA event timing](sm80/cuda/runtime/event.cu) - `sm_80` 12-20 17:34 <!-- lesson: sm80.cuda.runtime.event -->
- [x] 013. [Kernel function attributes](sm80/cuda/runtime/function_attributes.cu) - `sm_80` 12-20 17:52 <!-- lesson: sm80.cuda.runtime.function_attributes -->
- [x] 014. [Active blocks per multiprocessor](sm80/cuda/runtime/occupancy.cu) - `sm_80` 12-20 17:52 <!-- lesson: sm80.cuda.runtime.occupancy -->
- [x] 086. [Page-locked host allocation](sm80/cuda/runtime/pinned_host_alloc.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.runtime.pinned_host_alloc -->
- [x] 088. [Unified virtual addresses](sm80/cuda/runtime/unified_addressing.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.runtime.unified_addressing -->
- [x] 091. [Peer-access capability](sm80/cuda/runtime/peer_access_query.cu) - `sm_80` 12-22 08:00 <!-- lesson: sm80.cuda.runtime.peer_access_query -->
- [x] 092. [Non-blocking stream](sm80/cuda/runtime/stream_flags.cu) - `sm_80` 12-22 08:00 <!-- lesson: sm80.cuda.runtime.stream_flags -->
- [x] 093. [Cross-stream event dependency](sm80/cuda/runtime/stream_wait_event.cu) - `sm_80` 12-22 08:00 <!-- lesson: sm80.cuda.runtime.stream_wait_event -->
- [x] 094. [Stream priorities](sm80/cuda/runtime/stream_priority.cu) - `sm_80` 12-22 08:00 <!-- lesson: sm80.cuda.runtime.stream_priority -->
- [x] 100. [Device launch pool limit](sm80/cuda/runtime/pending_launch_limit.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.cuda.runtime.pending_launch_limit -->
- [x] 187. [Shared-memory occupancy limits](sm80/cuda/runtime/occupancy_shared.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.runtime.occupancy_shared -->
- [x] 205. [Stream-ordered allocation](sm80/cuda/runtime/async_alloc.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.runtime.async_alloc -->

</details>

<details><summary>cuda/execution (16 / 16)</summary>

- [x] 007. [Thread and block indices](sm80/cuda/execution/thread_index.cu) - `sm_80` 12-20 17:31 <!-- lesson: sm80.cuda.execution.thread_index -->
- [x] 008. [Grid and block dimensions](sm80/cuda/execution/grid_dim.cu) - `sm_80` 12-20 17:31 <!-- lesson: sm80.cuda.execution.grid_dim -->
- [x] 009. [Warp size](sm80/cuda/execution/warp_size.cu) - `sm_80` 12-20 17:31 <!-- lesson: sm80.cuda.execution.warp_size -->
- [x] 071. [Kernel launch bounds](sm80/cuda/execution/launch_bounds.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.execution.launch_bounds -->
- [x] 073. [Device inline function](sm80/cuda/execution/forceinline.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.execution.forceinline -->
- [x] 077. [Host/device/kernel function qualifiers](sm80/cuda/execution/function_qualifiers.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.execution.function_qualifiers -->
- [x] 080. [Multidimensional launches](sm80/cuda/execution/dim3.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.execution.dim3 -->
- [x] 098. [Device-side kernel launch](sm80/cuda/execution/device_launch.cu) - `sm_80` 12-22 08:22 <!-- lesson: sm80.cuda.execution.device_launch -->
- [x] 099. [CDP2 tail launch](sm80/cuda/execution/device_tail_launch.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.cuda.execution.device_tail_launch -->
- [x] 164. [Independent device child streams](sm80/cuda/execution/device_fire_forget.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.device_fire_forget -->
- [x] 169. [Recursive device function](sm80/cuda/execution/device_recursion.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.device_recursion -->
- [x] 171. [Device printf](sm80/cuda/execution/device_printf.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.device_printf -->
- [x] 172. [CUDA extended lambda](sm80/cuda/execution/extended_lambda.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.extended_lambda -->
- [x] 180. [Device-created named stream](sm80/cuda/execution/device_named_stream.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.device_named_stream -->
- [x] 182. [Device C++ allocation and lifetime](sm80/cuda/execution/device_new_delete.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.device_new_delete -->
- [x] 183. [Device virtual dispatch](sm80/cuda/execution/device_virtual.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.device_virtual -->

</details>

<details><summary>cuda/memory (25 / 25)</summary>

- [x] 015. [Shared memory](sm80/cuda/memory/shared_memory.cu) - `sm_80` 12-20 18:08 <!-- lesson: sm80.cuda.memory.shared_memory -->
- [x] 016. [Dynamic shared memory](sm80/cuda/memory/dynamic_shared.cu) - `sm_80` 12-20 18:31 <!-- lesson: sm80.cuda.memory.dynamic_shared -->
- [x] 019. [Shared address conversion](sm80/cuda/memory/cvta_generic_to_shared.cu) - `sm_80` 12-20 18:47 <!-- lesson: sm80.cuda.memory.cvta_generic_to_shared -->
- [x] 029. [atomicAdd](sm80/cuda/memory/atomic_add.cu) - `sm_80` 12-20 20:35 <!-- lesson: sm80.cuda.memory.atomic_add -->
- [x] 030. [atomicMax](sm80/cuda/memory/atomic_max.cu) - `sm_80` 12-20 20:35 <!-- lesson: sm80.cuda.memory.atomic_max -->
- [x] 031. [atomicMin](sm80/cuda/memory/atomic_min.cu) - `sm_80` 12-20 20:35 <!-- lesson: sm80.cuda.memory.atomic_min -->
- [x] 032. [atomicCAS](sm80/cuda/memory/atomic_cas.cu) - `sm_80` 12-20 20:35 <!-- lesson: sm80.cuda.memory.atomic_cas -->
- [x] 033. [atomicExch](sm80/cuda/memory/atomic_exch.cu) - `sm_80` 12-20 20:35 <!-- lesson: sm80.cuda.memory.atomic_exch -->
- [x] 072. [CUDA data alignment](sm80/cuda/memory/alignment.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.memory.alignment -->
- [x] 074. [Vectorized memory access](sm80/cuda/memory/vector_load.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.memory.vector_load -->
- [x] 078. [Restrict-qualified pointers](sm80/cuda/memory/restrict_pointer.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.memory.restrict_pointer -->
- [x] 083. [Automatic thread-private variables](sm80/cuda/memory/thread_private.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.memory.thread_private -->
- [x] 084. [Device global symbol](sm80/cuda/memory/device_symbol.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.memory.device_symbol -->
- [x] 085. [Constant memory](sm80/cuda/memory/constant_memory.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.memory.constant_memory -->
- [x] 087. [Mapped host memory](sm80/cuda/memory/mapped_host_memory.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.memory.mapped_host_memory -->
- [x] 089. [Managed memory](sm80/cuda/memory/managed_memory.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.memory.managed_memory -->
- [x] 090. [Managed global symbol](sm80/cuda/memory/managed_symbol.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.cuda.memory.managed_symbol -->
- [x] 166. [Reserve GPU virtual address space](sm80/cuda/memory/vmm_reserve.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.vmm_reserve -->
- [x] 167. [Create physical allocation handle](sm80/cuda/memory/vmm_physical.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.vmm_physical -->
- [x] 168. [Map physical memory into a virtual range](sm80/cuda/memory/vmm_mapping.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.vmm_mapping -->
- [x] 170. [Device heap allocation](sm80/cuda/memory/device_malloc.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.device_malloc -->
- [x] 174. [Double precision atomic sum](sm80/cuda/memory/atomic_add_double.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.atomic_add_double -->
- [x] 181. [Generic device address space](sm80/cuda/memory/generic_pointer.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.generic_pointer -->
- [x] 198. [atomicOr](sm80/cuda/memory/atomic_or.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.atomic_or -->
- [x] 280. [Export and import a VMM handle](sm80/cuda/memory/vmm_shareable_handle.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.memory.vmm_shareable_handle -->

</details>

<details><summary>cuda/synchronization (5 / 5)</summary>

- [x] 017. [Block synchronization](sm80/cuda/synchronization/syncthreads.cu) - `sm_80` 12-20 18:31 <!-- lesson: sm80.cuda.synchronization.syncthreads -->
- [x] 018. [Warp synchronization](sm80/cuda/synchronization/syncwarp.cu) - `sm_80` 12-20 18:31 <!-- lesson: sm80.cuda.synchronization.syncwarp -->
- [x] 034. [Device fence with atomic publication](sm80/cuda/synchronization/threadfence.cu) - `sm_80` 12-20 20:35 <!-- lesson: sm80.cuda.synchronization.threadfence -->
- [x] 095. [Cooperative thread block](sm80/cuda/synchronization/cooperative_block.cu) - `sm_80` 12-22 08:00 <!-- lesson: sm80.cuda.synchronization.cooperative_block -->
- [x] 097. [Cooperative grid synchronization](sm80/cuda/synchronization/cooperative_grid.cu) - `sm_80` 12-22 08:22 <!-- lesson: sm80.cuda.synchronization.cooperative_grid -->

</details>

<details><summary>cuda/warp (10 / 10)</summary>

- [x] 020. [Active warp lanes](sm80/cuda/warp/active_mask.cu) - `sm_80` 12-20 19:00 <!-- lesson: sm80.cuda.warp.active_mask -->
- [x] 021. [shfl sync](sm80/cuda/warp/shfl_sync.cu) - `sm_80` 12-20 19:14 <!-- lesson: sm80.cuda.warp.shfl_sync -->
- [x] 022. [shfl xor sync](sm80/cuda/warp/shfl_xor_sync.cu) - `sm_80` 12-20 19:23 <!-- lesson: sm80.cuda.warp.shfl_xor_sync -->
- [x] 023. [shfl up sync](sm80/cuda/warp/shfl_up_sync.cu) - `sm_80` 12-20 19:44 <!-- lesson: sm80.cuda.warp.shfl_up_sync -->
- [x] 024. [shfl down sync](sm80/cuda/warp/shfl_down_sync.cu) - `sm_80` 12-20 19:44 <!-- lesson: sm80.cuda.warp.shfl_down_sync -->
- [x] 025. [ballot sync](sm80/cuda/warp/ballot_sync.cu) - `sm_80` 12-20 20:04 <!-- lesson: sm80.cuda.warp.ballot_sync -->
- [x] 026. [any sync](sm80/cuda/warp/any_sync.cu) - `sm_80` 12-20 20:04 <!-- lesson: sm80.cuda.warp.any_sync -->
- [x] 027. [all sync](sm80/cuda/warp/all_sync.cu) - `sm_80` 12-20 20:04 <!-- lesson: sm80.cuda.warp.all_sync -->
- [x] 028. [reduce add sync](sm80/cuda/warp/reduce_add_sync.cu) - `sm_80` 12-20 20:35 <!-- lesson: sm80.cuda.warp.reduce_add_sync -->
- [x] 096. [Cooperative tile partition](sm80/cuda/warp/tiled_partition.cu) - `sm_80` 12-22 08:22 <!-- lesson: sm80.cuda.warp.tiled_partition -->

</details>

<details><summary>cuda/numeric (38 / 38)</summary>

- [x] 035. [half conversion](sm80/cuda/numeric/half_conversion.cu) - `sm_80` 12-20 21:00 <!-- lesson: sm80.cuda.numeric.half_conversion -->
- [x] 036. [half2 conversion](sm80/cuda/numeric/half2_conversion.cu) - `sm_80` 12-20 21:00 <!-- lesson: sm80.cuda.numeric.half2_conversion -->
- [x] 037. [bfloat16 conversion](sm80/cuda/numeric/bfloat16_conversion.cu) - `sm_80` 12-20 21:00 <!-- lesson: sm80.cuda.numeric.bfloat16_conversion -->
- [x] 038. [half to integer](sm80/cuda/numeric/half_to_integer.cu) - `sm_80` 12-20 21:00 <!-- lesson: sm80.cuda.numeric.half_to_integer -->
- [x] 039. [half add](sm80/cuda/numeric/half_add.cu) - `sm_80` 12-20 21:00 <!-- lesson: sm80.cuda.numeric.half_add -->
- [x] 040. [half sub](sm80/cuda/numeric/half_sub.cu) - `sm_80` 12-20 21:00 <!-- lesson: sm80.cuda.numeric.half_sub -->
- [x] 041. [half mul](sm80/cuda/numeric/half_mul.cu) - `sm_80` 12-20 21:00 <!-- lesson: sm80.cuda.numeric.half_mul -->
- [x] 042. [half div](sm80/cuda/numeric/half_div.cu) - `sm_80` 12-20 21:00 <!-- lesson: sm80.cuda.numeric.half_div -->
- [x] 043. [half neg](sm80/cuda/numeric/half_neg.cu) - `sm_80` 12-20 21:00 <!-- lesson: sm80.cuda.numeric.half_neg -->
- [x] 044. [half fma](sm80/cuda/numeric/half_fma.cu) - `sm_80` 12-20 21:00 <!-- lesson: sm80.cuda.numeric.half_fma -->
- [x] 045. [half max](sm80/cuda/numeric/half_max.cu) - `sm_80` 12-20 21:00 <!-- lesson: sm80.cuda.numeric.half_max -->
- [x] 046. [half min](sm80/cuda/numeric/half_min.cu) - `sm_80` 12-21 09:35 <!-- lesson: sm80.cuda.numeric.half_min -->
- [x] 047. [half compare](sm80/cuda/numeric/half_compare.cu) - `sm_80` 12-21 09:35 <!-- lesson: sm80.cuda.numeric.half_compare -->
- [x] 048. [half2 add](sm80/cuda/numeric/half2_add.cu) - `sm_80` 12-21 09:54 <!-- lesson: sm80.cuda.numeric.half2_add -->
- [x] 049. [half2 mul](sm80/cuda/numeric/half2_mul.cu) - `sm_80` 12-21 10:11 <!-- lesson: sm80.cuda.numeric.half2_mul -->
- [x] 050. [half2 max](sm80/cuda/numeric/half2_max.cu) - `sm_80` 12-21 10:11 <!-- lesson: sm80.cuda.numeric.half2_max -->
- [x] 051. [fmaf rn](sm80/cuda/numeric/fmaf_rn.cu) - `sm_80` 12-21 10:11 <!-- lesson: sm80.cuda.numeric.fmaf_rn -->
- [x] 052. [expf](sm80/cuda/numeric/expf.cu) - `sm_80` 12-21 10:11 <!-- lesson: sm80.cuda.numeric.expf -->
- [x] 053. [frcp rn](sm80/cuda/numeric/frcp_rn.cu) - `sm_80` 12-21 10:11 <!-- lesson: sm80.cuda.numeric.frcp_rn -->
- [x] 054. [fdividef](sm80/cuda/numeric/fdividef.cu) - `sm_80` 12-21 10:11 <!-- lesson: sm80.cuda.numeric.fdividef -->
- [x] 055. [float to tf32](sm80/cuda/numeric/float_to_tf32.cu) - `sm_80` 12-21 10:47 <!-- lesson: sm80.cuda.numeric.float_to_tf32 -->
- [x] 056. [Float integer bit interpretation](sm80/cuda/numeric/bitcast.cu) - `sm_80` 12-21 10:47 <!-- lesson: sm80.cuda.numeric.bitcast -->
- [x] 101. [__sinf](sm80/cuda/numeric/sinf.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.cuda.numeric.sinf -->
- [x] 102. [__cosf](sm80/cuda/numeric/cosf.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.cuda.numeric.cosf -->
- [x] 103. [rsqrtf](sm80/cuda/numeric/rsqrtf.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.cuda.numeric.rsqrtf -->
- [x] 104. [sqrtf](sm80/cuda/numeric/sqrtf.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.cuda.numeric.sqrtf -->
- [x] 105. [Explicit addition rounding](sm80/cuda/numeric/rounding_modes.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.cuda.numeric.rounding_modes -->
- [x] 106. [Floating-point special values](sm80/cuda/numeric/ieee_special.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.cuda.numeric.ieee_special -->
- [x] 107. [Population count](sm80/cuda/numeric/popc.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.cuda.numeric.popc -->
- [x] 108. [Count leading zero bits](sm80/cuda/numeric/clz.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.cuda.numeric.clz -->
- [x] 158. [Two-component CUDA vector](sm80/cuda/numeric/float2_vector.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.float2_vector -->
- [x] 173. [Double precision and FP32 spacing](sm80/cuda/numeric/double_precision.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.double_precision -->
- [x] 193. [__byte_perm](sm80/cuda/numeric/byte_perm.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.byte_perm -->
- [x] 194. [__ffs](sm80/cuda/numeric/ffs.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.ffs -->
- [x] 195. [__umulhi](sm80/cuda/numeric/umulhi.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.umulhi -->
- [x] 196. [Packed BF16 pair conversion](sm80/cuda/numeric/bfloat162_conversion.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.bfloat162_conversion -->
- [x] 197. [FP16/BF16 bit reinterpretation](sm80/cuda/numeric/low_precision_bitcast.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.low_precision_bitcast -->
- [x] 219. [Philox device RNG](sm80/cuda/numeric/philox_uniform.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.numeric.philox_uniform -->

</details>

<details><summary>ptx/execution (1 / 1)</summary>

- [x] 057. [PTX lane index](sm80/ptx/execution/laneid.cu) - `sm_80` 12-21 10:56 <!-- lesson: sm80.ptx.execution.laneid -->

</details>

<details><summary>ptx/numeric (8 / 8)</summary>

- [x] 058. [Bitwise register move](sm80/ptx/numeric/mov_b32.cu) - `sm_80` 12-21 10:56 <!-- lesson: sm80.ptx.numeric.mov_b32 -->
- [x] 188. [ex2.approx.ftz.f32](sm80/ptx/numeric/ex2_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.ex2_approx -->
- [x] 189. [lg2.approx.ftz.f32](sm80/ptx/numeric/lg2_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.lg2_approx -->
- [x] 190. [rcp.approx.ftz.f32](sm80/ptx/numeric/rcp_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.rcp_approx -->
- [x] 191. [sqrt.approx.ftz.f32](sm80/ptx/numeric/sqrt_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.sqrt_approx -->
- [x] 192. [rsqrt.approx.ftz.f32](sm80/ptx/numeric/rsqrt_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.rsqrt_approx -->
- [x] 284. [PTX predicate selection](sm80/ptx/numeric/selp.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.numeric.selp -->
- [x] 285. [PTX zero-extension conversion](sm80/ptx/numeric/cvt_u64_u32.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.numeric.cvt_u64_u32 -->

</details>

<details><summary>ptx/memory (7 / 7)</summary>

- [x] 059. [Global load](sm80/ptx/memory/ld_global.cu) - `sm_80` 12-21 11:08 <!-- lesson: sm80.ptx.memory.ld_global -->
- [x] 060. [Global store](sm80/ptx/memory/st_global.cu) - `sm_80` 12-21 11:30 <!-- lesson: sm80.ptx.memory.st_global -->
- [x] 061. [Shared load](sm80/ptx/memory/ld_shared.cu) - `sm_80` 12-21 11:30 <!-- lesson: sm80.ptx.memory.ld_shared -->
- [x] 062. [Shared store](sm80/ptx/memory/st_shared.cu) - `sm_80` 12-21 11:30 <!-- lesson: sm80.ptx.memory.st_shared -->
- [x] 201. [Volatile vector global load](sm80/ptx/memory/ld_global_volatile.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.memory.ld_global_volatile -->
- [x] 202. [Cache-global vector load](sm80/ptx/memory/ld_global_cg_vector.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.memory.ld_global_cg_vector -->
- [x] 265. [Release reduction counter](sm80/ptx/memory/red_release_counter.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.memory.red_release_counter -->

</details>

<details><summary>ptx/synchronization (5 / 5)</summary>

- [x] 063. [Named CTA barrier](sm80/ptx/synchronization/bar_sync.cu) - `sm_80` 12-21 14:31 <!-- lesson: sm80.ptx.synchronization.bar_sync -->
- [x] 070. [mbarrier arrival and state](sm80/ptx/synchronization/mbarrier_arrive.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.ptx.synchronization.mbarrier_arrive -->
- [x] 079. [Split CTA named barrier](sm80/ptx/synchronization/bar_arrive.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.ptx.synchronization.bar_arrive -->
- [x] 204. [System-scope CAS memory ordering](sm80/ptx/synchronization/atom_cas_memory_order.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.synchronization.atom_cas_memory_order -->
- [x] 263. [Runtime named warpgroup barrier](sm80/ptx/synchronization/named_warpgroup_barrier.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.synchronization.named_warpgroup_barrier -->

</details>

<details><summary>ptx/async (5 / 5)</summary>

- [x] 064. [cp.async](sm80/ptx/async/cp_async.cu) - `sm_80` 12-21 14:42 <!-- lesson: sm80.ptx.async.cp_async -->
- [x] 065. [cp.async.cg](sm80/ptx/async/cp_async_cg.cu) - `sm_80` 12-21 14:54 <!-- lesson: sm80.ptx.async.cp_async_cg -->
- [x] 203. [cp.async source-size zero fill](sm80/ptx/async/cp_async_zero_fill.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.async.cp_async_zero_fill -->
- [x] 261. [cp.async with explicit L2 policy](sm80/ptx/async/cp_async_cache_policy.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.async.cp_async_cache_policy -->
- [x] 262. [4-byte cp.async zero fill](sm80/ptx/async/cp_async_ca_zero_fill.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.async.cp_async_ca_zero_fill -->

</details>

<details><summary>ptx/matrix (4 / 4)</summary>

- [x] 066. [ldmatrix](sm80/ptx/matrix/ldmatrix.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.ptx.matrix.ldmatrix -->
- [x] 067. [ldmatrix transpose](sm80/ptx/matrix/ldmatrix_trans.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.ptx.matrix.ldmatrix_trans -->
- [x] 068. [mma.sync f32 accumulator](sm80/ptx/matrix/mma_sync_f32.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.ptx.matrix.mma_sync_f32 -->
- [x] 069. [mma.sync f16 accumulator](sm80/ptx/matrix/mma_sync_f16.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.ptx.matrix.mma_sync_f16 -->

</details>

<details><summary>combination/warp (3 / 5)</summary>

- [x] 075. [Warp shuffle reduction](sm80/combination/warp/warp_reduce.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.combination.warp.warp_reduce -->
- [x] 117. [Divergent and converged warp branches](sm80/combination/warp/warp_divergence.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.warp.warp_divergence -->
- [x] 165. [Warp predicate compaction](sm80/combination/warp/warp_compaction.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.warp.warp_compaction -->
- [ ] 199. [Contiguous and strided subwarp reduction](sm80/combination/warp/subwarp_reduce.cu) - `sm_80`  <!-- lesson: sm80.combination.warp.subwarp_reduce -->
- [ ] 200. [Half-warp maximum](sm80/combination/warp/half_warp_max.cu) - `sm_80`  <!-- lesson: sm80.combination.warp.half_warp_max -->

</details>

<details><summary>combination/memory (4 / 13)</summary>

- [x] 076. [Float maximum via CAS](sm80/combination/memory/atomic_max_float.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.combination.memory.atomic_max_float -->
- [x] 115. [Coalesced tiled transpose](sm80/combination/memory/transpose_tiled.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.memory.transpose_tiled -->
- [ ] 157. [Chunked constant-memory staging](sm80/combination/memory/constant_chunking.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.constant_chunking -->
- [x] 159. [Array of structures and structure of arrays](sm80/combination/memory/aos_soa.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.memory.aos_soa -->
- [ ] 212. [Paged KV-cache indexing](sm80/combination/memory/paged_kv_cache.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.paged_kv_cache -->
- [ ] 213. [Clear unused cache rows](sm80/combination/memory/kv_cache_clear_tail.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.kv_cache_clear_tail -->
- [ ] 224. [Packed repetition-mask update](sm80/combination/memory/sampling_penalty_mask.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.sampling_penalty_mask -->
- [ ] 246. [Shared candidate buffer with global overflow](sm80/combination/memory/candidate_spill.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.candidate_spill -->
- [ ] 247. [Byte interleave using permutation](sm80/combination/memory/byte_interleave_0189.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.byte_interleave_0189 -->
- [x] 248. [XOR swizzle for shared-memory tiles](sm80/combination/memory/xor_shared_swizzle.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.memory.xor_shared_swizzle -->
- [ ] 249. [Group-padded scale layout transpose](sm80/combination/memory/transpose_scale_layout.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.transpose_scale_layout -->
- [ ] 268. [Lamport three-buffer rotation](sm80/combination/memory/lamport_triple_buffer.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.lamport_triple_buffer -->
- [ ] 276. [Pack-transpose FP8 V registers](sm80/combination/memory/fp8_v_transpose_pack.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.fp8_v_transpose_pack -->

</details>

<details><summary>combination/execution (4 / 7)</summary>

- [x] 081. [Bounds checked launch](sm80/combination/execution/predicated_tail.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.combination.execution.predicated_tail -->
- [x] 082. [Vector addition over a partial final block](sm80/combination/execution/vector_add.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.combination.execution.vector_add -->
- [x] 109. [Grid-stride loop](sm80/combination/execution/grid_stride.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.combination.execution.grid_stride -->
- [ ] 116. [Linearization of multidimensional lanes](sm80/combination/execution/warp_linearization.cu) - `sm_80`  <!-- lesson: sm80.combination.execution.warp_linearization -->
- [ ] 163. [Recursive device work decomposition](sm80/combination/execution/recursive_device_launch.cu) - `sm_80`  <!-- lesson: sm80.combination.execution.recursive_device_launch -->
- [ ] 186. [Adaptive child grid sizes](sm80/combination/execution/adaptive_child_grid.cu) - `sm_80`  <!-- lesson: sm80.combination.execution.adaptive_child_grid -->
- [x] 252. [Persistent CTA work queue](sm80/combination/execution/persistent_work_queue.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.execution.persistent_work_queue -->

</details>

<details><summary>combination/image (2 / 9)</summary>

- [x] 110. [Independent pixel conversion](sm80/combination/image/grayscale.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.combination.image.grayscale -->
- [x] 111. [Neighborhood average with boundary checks](sm80/combination/image/image_blur.cu) - `sm_80` 12-22 10:15 <!-- lesson: sm80.combination.image.image_blur -->
- [ ] 118. [Direct convolution with zero padding](sm80/combination/image/convolution_direct.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_direct -->
- [ ] 119. [convolution constant](sm80/combination/image/convolution_constant.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_constant -->
- [ ] 120. [convolution halo](sm80/combination/image/convolution_halo.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_halo -->
- [ ] 121. [convolution cached halo](sm80/combination/image/convolution_cached_halo.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_cached_halo -->
- [ ] 152. [Batched multichannel convolution](sm80/combination/image/cnn_forward.cu) - `sm_80`  <!-- lesson: sm80.combination.image.cnn_forward -->
- [ ] 154. [Pooling and activation](sm80/combination/image/pooling_activation.cu) - `sm_80`  <!-- lesson: sm80.combination.image.pooling_activation -->
- [ ] 155. [Convolution input and filter gradients](sm80/combination/image/convolution_gradients.cu) - `sm_80`  <!-- lesson: sm80.combination.image.convolution_gradients -->

</details>

<details><summary>combination/matrix (5 / 22)</summary>

- [x] 112. [One thread per matrix output](sm80/combination/matrix/matmul_naive.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.matrix.matmul_naive -->
- [x] 113. [Shared-memory tiled matrix multiplication](sm80/combination/matrix/matmul_tiled.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.matrix.matmul_tiled -->
- [x] 114. [Thread-coarsened matrix multiplication](sm80/combination/matrix/matmul_coarsened.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.matrix.matmul_coarsened -->
- [ ] 153. [Convolution lowering to GEMM](sm80/combination/matrix/im2col_gemm.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.im2col_gemm -->
- [ ] 229. [Grouped GEMM tile map](sm80/combination/matrix/grouped_tile_map.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.grouped_tile_map -->
- [ ] 231. [Split-K partial GEMM reduction](sm80/combination/matrix/splitk_reduce.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.splitk_reduce -->
- [ ] 232. [BF16 high plus scaled residual weight](sm80/combination/matrix/bf16_residual_weight.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.bf16_residual_weight -->
- [x] 233. [Online softmax with weighted values](sm80/combination/matrix/online_softmax.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.matrix.online_softmax -->
- [ ] 234. [Causal attention mask](sm80/combination/matrix/attention_causal_mask.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.attention_causal_mask -->
- [x] 235. [Combine split-K attention outputs](sm80/combination/matrix/attention_splitk_combine.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.matrix.attention_splitk_combine -->
- [ ] 236. [Block-sparse attention tile compaction](sm80/combination/matrix/attention_sparse_tiles.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.attention_sparse_tiles -->
- [ ] 237. [Persistent tiled attention task assignment](sm80/combination/matrix/attention_tile_schedule.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.attention_tile_schedule -->
- [ ] 250. [Blockwise scaled partial GEMM](sm80/combination/matrix/blockwise_scaled_gemm.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.blockwise_scaled_gemm -->
- [ ] 251. [Warp prefix task lookup](sm80/combination/matrix/grouped_tile_scan.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.grouped_tile_scan -->
- [ ] 253. [Reverse zigzag tile traversal](sm80/combination/matrix/reverse_tile_schedule.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.reverse_tile_schedule -->
- [ ] 254. [Two projections sharing input registers](sm80/combination/matrix/paired_dot_product.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.paired_dot_product -->
- [ ] 255. [Gated channel mixing epilogue](sm80/combination/matrix/gated_channel_mix.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.gated_channel_mix -->
- [ ] 256. [Gated mix with fused RMS normalization](sm80/combination/matrix/gated_mix_rmsnorm.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.gated_mix_rmsnorm -->
- [ ] 269. [STEM strided sample-group reduction](sm80/combination/matrix/stem_sample_group_sum.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.stem_sample_group_sum -->
- [ ] 272. [STEM Frobenius score epilogue](sm80/combination/matrix/stem_frobenius_epilogue.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.stem_frobenius_epilogue -->
- [ ] 274. [Sparse mask with sink, window and diagonal](sm80/combination/matrix/stem_sparse_mask.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.stem_sparse_mask -->
- [ ] 278. [Sigmoid gate over GEMM output](sm80/combination/matrix/gated_mla_epilogue.cu) - `sm_80`  <!-- lesson: sm80.combination.matrix.gated_mla_epilogue -->

</details>

<details><summary>combination/stencil (0 / 3)</summary>

- [ ] 122. [Seven-point 3D stencil](sm80/combination/stencil/stencil_3d.cu) - `sm_80`  <!-- lesson: sm80.combination.stencil.stencil_3d -->
- [ ] 123. [Shared-memory stencil plane](sm80/combination/stencil/stencil_shared_plane.cu) - `sm_80`  <!-- lesson: sm80.combination.stencil.stencil_shared_plane -->
- [ ] 124. [Rolling stencil register tile](sm80/combination/stencil/stencil_register_rolling.cu) - `sm_80`  <!-- lesson: sm80.combination.stencil.stencil_register_rolling -->

</details>

<details><summary>combination/histogram (0 / 4)</summary>

- [ ] 125. [histogram global](sm80/combination/histogram/histogram_global.cu) - `sm_80`  <!-- lesson: sm80.combination.histogram.histogram_global -->
- [ ] 126. [histogram private](sm80/combination/histogram/histogram_private.cu) - `sm_80`  <!-- lesson: sm80.combination.histogram.histogram_private -->
- [ ] 127. [histogram aggregate](sm80/combination/histogram/histogram_aggregate.cu) - `sm_80`  <!-- lesson: sm80.combination.histogram.histogram_aggregate -->
- [ ] 225. [Shared expert histogram](sm80/combination/histogram/expert_route_counts.cu) - `sm_80`  <!-- lesson: sm80.combination.histogram.expert_route_counts -->

</details>

<details><summary>combination/reduction (5 / 12)</summary>

- [x] 128. [Shared-memory reduction tree](sm80/combination/reduction/block_reduction.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.reduction.block_reduction -->
- [x] 129. [Hierarchical coarsened reduction](sm80/combination/reduction/coarsened_reduction.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.reduction.coarsened_reduction -->
- [ ] 209. [Warp RMS normalization](sm80/combination/reduction/rmsnorm.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.rmsnorm -->
- [x] 210. [Multi-warp RMS normalization](sm80/combination/reduction/multiwarp_rmsnorm.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.reduction.multiwarp_rmsnorm -->
- [x] 216. [Stable warp softmax](sm80/combination/reduction/stable_softmax.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.reduction.stable_softmax -->
- [x] 217. [Merge split softmax statistics](sm80/combination/reduction/softmax_merge_stats.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.reduction.softmax_merge_stats -->
- [ ] 223. [Gumbel-max token selection](sm80/combination/reduction/gumbel_argmax.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.gumbel_argmax -->
- [ ] 257. [Merge split hidden-dimension norm](sm80/combination/reduction/split_hidden_norm.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.split_hidden_norm -->
- [ ] 259. [Two-shot logical-rank allreduce](sm80/combination/reduction/two_shot_allreduce.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.two_shot_allreduce -->
- [ ] 260. [Reduce, residual add and RMSNorm](sm80/combination/reduction/allreduce_residual_rmsnorm.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.allreduce_residual_rmsnorm -->
- [ ] 270. [STEM max-downsampled V norm](sm80/combination/reduction/stem_v_norm_down.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.stem_v_norm_down -->
- [ ] 271. [STEM value-norm bias normalization](sm80/combination/reduction/stem_vbias_normalize.cu) - `sm_80`  <!-- lesson: sm80.combination.reduction.stem_vbias_normalize -->

</details>

<details><summary>combination/scan (5 / 9)</summary>

- [x] 130. [Kogge-Stone inclusive scan](sm80/combination/scan/kogge_stone.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.kogge_stone -->
- [ ] 131. [Brent-Kung work-efficient inclusive scan](sm80/combination/scan/brent_kung.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.brent_kung -->
- [x] 132. [Inclusive to exclusive prefix scan](sm80/combination/scan/scan_exclusive.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.scan_exclusive -->
- [x] 133. [Three-phase coarsened scan](sm80/combination/scan/scan_coarsened.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.scan_coarsened -->
- [x] 134. [Multi-block hierarchical prefix scan](sm80/combination/scan/scan_hierarchical.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.scan_hierarchical -->
- [x] 135. [Single-launch cooperative scan](sm80/combination/scan/scan_cooperative.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.scan_cooperative -->
- [ ] 177. [Adjacent-block single-pass scan](sm80/combination/scan/scan_adjacent.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.scan_adjacent -->
- [ ] 222. [Nucleus sampling prefix cutoff](sm80/combination/scan/top_p_cutoff.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.top_p_cutoff -->
- [ ] 226. [Expert prefix offsets and padded tiles](sm80/combination/scan/expert_prefix_offsets.cu) - `sm_80`  <!-- lesson: sm80.combination.scan.expert_prefix_offsets -->

</details>

<details><summary>combination/sorting (2 / 18)</summary>

- [ ] 136. [Stable parallel merge using co-rank](sm80/combination/sorting/merge_corank.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.merge_corank -->
- [ ] 137. [Tiled shared-memory merge](sm80/combination/sorting/merge_tiled.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.merge_tiled -->
- [ ] 138. [Circular shared-memory merge buffers](sm80/combination/sorting/merge_ring_buffer.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.merge_ring_buffer -->
- [x] 139. [Stable radix bit partition](sm80/combination/sorting/radix_partition.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.sorting.radix_partition -->
- [x] 140. [Stable two-bit radix sort](sm80/combination/sorting/radix_sort.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.sorting.radix_sort -->
- [ ] 141. [Parallel bottom-up merge sort](sm80/combination/sorting/merge_sort.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.merge_sort -->
- [ ] 178. [Circular merge with retained inputs](sm80/combination/sorting/merge_ring_refill.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.merge_ring_refill -->
- [ ] 179. [Two records per lane in radix sort](sm80/combination/sorting/radix_coarsened.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.radix_coarsened -->
- [ ] 220. [Warp bitonic candidate selection](sm80/combination/sorting/warp_bitonic_topk.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.warp_bitonic_topk -->
- [ ] 221. [Merge independent local top-K lists](sm80/combination/sorting/merge_local_topk.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.merge_local_topk -->
- [ ] 239. [Ordered FP32 radix keys](sm80/combination/sorting/ordered_float_key.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.ordered_float_key -->
- [ ] 240. [Coarse top-K bins from FP16](sm80/combination/sorting/fp16_coarse_key.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.fp16_coarse_key -->
- [ ] 241. [Exact FP16 bin boundary in FP32](sm80/combination/sorting/fp16_rounding_boundary.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.fp16_rounding_boundary -->
- [ ] 242. [Find a rank threshold with histogram prefix sums](sm80/combination/sorting/histogram_rank_threshold.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.histogram_rank_threshold -->
- [ ] 243. [Refine top-K boundary with 11-11-10 radix passes](sm80/combination/sorting/radix_refine_boundary.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.radix_refine_boundary -->
- [ ] 244. [Exact top-K tie backfill](sm80/combination/sorting/topk_equal_ties.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.topk_equal_ties -->
- [ ] 245. [Sampled top-K threshold with exact fallback](sm80/combination/sorting/topk_sampled_fallback.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.topk_sampled_fallback -->
- [ ] 273. [BF16 radix selection by count](sm80/combination/sorting/stem_radix_budget.cu) - `sm_80`  <!-- lesson: sm80.combination.sorting.stem_radix_budget -->

</details>

<details><summary>combination/sparse (0 / 5)</summary>

- [ ] 142. [COO sparse matrix-vector multiply](sm80/combination/sparse/spmv_coo.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_coo -->
- [ ] 143. [CSR sparse matrix-vector multiply](sm80/combination/sparse/spmv_csr.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_csr -->
- [ ] 144. [ELL sparse matrix-vector multiply](sm80/combination/sparse/spmv_ell.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_ell -->
- [ ] 145. [Hybrid ELL-COO sparse multiply](sm80/combination/sparse/spmv_hybrid.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_hybrid -->
- [ ] 146. [Jagged diagonal sparse multiply](sm80/combination/sparse/spmv_jds.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_jds -->

</details>

<details><summary>combination/graph (0 / 5)</summary>

- [ ] 147. [BFS vertex push](sm80/combination/graph/bfs_vertex_push.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_vertex_push -->
- [ ] 148. [BFS vertex pull](sm80/combination/graph/bfs_vertex_pull.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_vertex_pull -->
- [ ] 149. [BFS edge](sm80/combination/graph/bfs_edge.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_edge -->
- [ ] 150. [BFS frontier compaction](sm80/combination/graph/bfs_frontier.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_frontier -->
- [ ] 151. [BFS shared frontier privatization](sm80/combination/graph/bfs_private_frontier.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_private_frontier -->

</details>

<details><summary>combination/algorithms (0 / 10)</summary>

- [ ] 156. [Hoist reusable work across kernels](sm80/combination/algorithms/loop_fission.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.loop_fission -->
- [ ] 160. [Scatter versus gather](sm80/combination/algorithms/scatter_gather.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.scatter_gather -->
- [ ] 161. [Cutoff neighborhood binning](sm80/combination/algorithms/cutoff_binning.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.cutoff_binning -->
- [ ] 185. [Four-way spatial partition](sm80/combination/algorithms/quadrant_partition.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.quadrant_partition -->
- [ ] 227. [Atomic expert-local routing](sm80/combination/algorithms/expert_row_route.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.expert_row_route -->
- [ ] 228. [Locate an expert by cumulative row offsets](sm80/combination/algorithms/expert_group_lookup.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.expert_group_lookup -->
- [ ] 230. [Weighted MoE output reduction](sm80/combination/algorithms/moe_weighted_gather.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.moe_weighted_gather -->
- [ ] 238. [Greedy decode tile load balancing](sm80/combination/algorithms/greedy_tile_schedule.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.greedy_tile_schedule -->
- [ ] 275. [Absolute-position sparse attention budget](sm80/combination/algorithms/stem_prompt_budget.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.stem_prompt_budget -->
- [ ] 279. [Cooperative count and route](sm80/combination/algorithms/cooperative_expert_route.cu) - `sm_80`  <!-- lesson: sm80.combination.algorithms.cooperative_expert_route -->

</details>

<details><summary>combination/async (2 / 2)</summary>

- [x] 162. [Double-buffered CUDA streams](sm80/combination/async/stream_pipeline.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.async.stream_pipeline -->
- [x] 264. [Two-stage cp.async pipeline](sm80/combination/async/cp_async_double_buffer.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.async.cp_async_double_buffer -->

</details>

<details><summary>combination/numeric (0 / 11)</summary>

- [ ] 175. [Fused versus separately rounded operations](sm80/combination/numeric/fma_rounding.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.fma_rounding -->
- [ ] 176. [Floating-point addition order](sm80/combination/numeric/fp_order.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.fp_order -->
- [ ] 184. [Shared Gaussian elimination with partial pivoting](sm80/combination/numeric/gaussian_pivot.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.gaussian_pivot -->
- [ ] 207. [SiLU gate and multiply](sm80/combination/numeric/silu_gate.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.silu_gate -->
- [ ] 208. [Sigmoid, ReLU and softplus](sm80/combination/numeric/activation_functions.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.activation_functions -->
- [ ] 211. [NeoX rotary position embedding](sm80/combination/numeric/rope_neox.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.rope_neox -->
- [ ] 214. [RMSNorm followed by RoPE](sm80/combination/numeric/rope_rmsnorm.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.rope_rmsnorm -->
- [ ] 215. [Sign-sensitive repetition penalty](sm80/combination/numeric/repetition_penalty.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.repetition_penalty -->
- [ ] 218. [Guarded Gumbel transform](sm80/combination/numeric/gumbel_noise.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.gumbel_noise -->
- [ ] 258. [BF16 ordered radix threshold](sm80/combination/numeric/bf16_ordered_threshold.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.bf16_ordered_threshold -->
- [ ] 277. [Fast constant division and modulo](sm80/combination/numeric/fast_divmod.cu) - `sm_80`  <!-- lesson: sm80.combination.numeric.fast_divmod -->

</details>

<details><summary>cuda/async (1 / 1)</summary>

- [x] 206. [CUDA pipeline intrinsics](sm80/cuda/async/pipeline_intrinsics.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.async.pipeline_intrinsics -->

</details>

<details><summary>combination/synchronization (1 / 2)</summary>

- [x] 266. [Last-arriving CTA reduction](sm80/combination/synchronization/last_cta_reduce.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.synchronization.last_cta_reduce -->
- [ ] 267. [Lamport negative-zero sentinel](sm80/combination/synchronization/lamport_sentinel.cu) - `sm_80`  <!-- lesson: sm80.combination.synchronization.lamport_sentinel -->

</details>

<details><summary>cuda/scan (1 / 1)</summary>

- [x] 281. [CUB block exclusive scan](sm80/cuda/scan/cub_block_scan.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.scan.cub_block_scan -->

</details>

<details><summary>cuda/reduction (1 / 1)</summary>

- [x] 282. [CUB block reduction](sm80/cuda/reduction/cub_block_reduce.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.reduction.cub_block_reduce -->

</details>

<details><summary>cuda/sorting (1 / 1)</summary>

- [x] 283. [CUB block radix sort key-value](sm80/cuda/sorting/cub_radix_sort.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.sorting.cub_radix_sort -->

</details>

</details>

<details><summary>Hopper / SM90 (42 / 42)</summary>

<details><summary>ptx/synchronization (4 / 4)</summary>

- [x] 286. [mbarrier phase parity](sm90/ptx/synchronization/mbarrier_parity.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.synchronization.mbarrier_parity -->
- [x] 309. [Nonblocking mbarrier.test_wait parity](sm90/ptx/synchronization/mbarrier_test_parity.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.synchronization.mbarrier_test_parity -->
- [x] 310. [Remote cluster mbarrier arrival](sm90/ptx/synchronization/cluster_barrier_remote.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.ptx.synchronization.cluster_barrier_remote -->
- [x] 311. [Remote cluster mbarrier transaction](sm90/ptx/synchronization/cluster_barrier_tx.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.ptx.synchronization.cluster_barrier_tx -->

</details>

<details><summary>ptx/matrix (8 / 8)</summary>

- [x] 287. [stmatrix](sm90/ptx/matrix/stmatrix.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.matrix.stmatrix -->
- [x] 288. [stmatrix transpose](sm90/ptx/matrix/stmatrix_trans.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.matrix.stmatrix_trans -->
- [x] 298. [WGMMA shared/shared](sm90/ptx/matrix/wgmma_ss.cu) - `sm_90a` 12-26 01:10 <!-- lesson: sm90.ptx.matrix.wgmma_ss -->
- [x] 299. [WGMMA register/shared](sm90/ptx/matrix/wgmma_rs.cu) - `sm_90a` 12-26 01:10 <!-- lesson: sm90.ptx.matrix.wgmma_rs -->
- [x] 316. [WGMMA e4m3.e4m3](sm90/ptx/matrix/wgmma_fp8_ss.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.matrix.wgmma_fp8_ss -->
- [x] 317. [WGMMA bf16.bf16](sm90/ptx/matrix/wgmma_bf16_ss.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.matrix.wgmma_bf16_ss -->
- [x] 324. [Register/shared WGMMA e4m3.e4m3](sm90/ptx/matrix/wgmma_fp8_rs.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.matrix.wgmma_fp8_rs -->
- [x] 325. [Register/shared WGMMA bf16.bf16](sm90/ptx/matrix/wgmma_bf16_rs.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.matrix.wgmma_bf16_rs -->

</details>

<details><summary>cuda/numeric (4 / 4)</summary>

- [x] 289. [FP8 conversion](sm90/cuda/numeric/fp8_conversion.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.numeric.fp8_conversion -->
- [x] 290. [FP8 raw conversion](sm90/cuda/numeric/fp8_raw_conversion.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.numeric.fp8_raw_conversion -->
- [x] 291. [Packed FP8 conversion](sm90/cuda/numeric/fp8x2_conversion.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.numeric.fp8x2_conversion -->
- [x] 302. [Packed FP8 x4 conversion](sm90/cuda/numeric/fp8x4_conversion.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.numeric.fp8x4_conversion -->

</details>

<details><summary>cuda/cluster (1 / 1)</summary>

- [x] 292. [Thread block cluster](sm90/cuda/cluster/cluster_group.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.cluster.cluster_group -->

</details>

<details><summary>ptx/async (3 / 3)</summary>

- [x] 293. [Bulk global to shared copy](sm90/ptx/async/bulk_load.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.async.bulk_load -->
- [x] 294. [Bulk shared to global copy](sm90/ptx/async/bulk_store.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.async.bulk_store -->
- [x] 312. [Async proxy fence for global data](sm90/ptx/async/fence_proxy_global.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.ptx.async.fence_proxy_global -->

</details>

<details><summary>cuda/tma (1 / 1)</summary>

- [x] 295. [Tensor map descriptor](sm90/cuda/tma/tensor_map.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.tma.tensor_map -->

</details>

<details><summary>ptx/tma (3 / 3)</summary>

- [x] 296. [Tensor map load](sm90/ptx/tma/tma_load.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.tma.tma_load -->
- [x] 297. [Tensor map store](sm90/ptx/tma/tma_store.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.tma.tma_store -->
- [x] 315. [Device-side tensor map update](sm90/ptx/tma/tensormap_replace.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.tma.tensormap_replace -->

</details>

<details><summary>ptx/execution (1 / 1)</summary>

- [x] 300. [Warpgroup register budget](sm90/ptx/execution/setmaxnreg.cu) - `sm_90a` 12-26 01:10 <!-- lesson: sm90.ptx.execution.setmaxnreg -->

</details>

<details><summary>cuda/runtime (3 / 3)</summary>

- [x] 301. [Driver entry point lookup](sm90/cuda/runtime/driver_entry_point.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.runtime.driver_entry_point -->
- [x] 303. [Programmatic dependent launch](sm90/cuda/runtime/programmatic_launch.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.runtime.programmatic_launch -->
- [x] 323. [Runtime cluster launch attribute](sm90/cuda/runtime/cluster_launch_attribute.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.runtime.cluster_launch_attribute -->

</details>

<details><summary>combination/numeric (4 / 4)</summary>

- [x] 304. [Half-warp FP8 block quantization](sm90/combination/numeric/fp8_block_quant.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.combination.numeric.fp8_block_quant -->
- [x] 305. [Scaled FP8 vector body plus scalar tail](sm90/combination/numeric/fp8_scale_tail.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.combination.numeric.fp8_scale_tail -->
- [x] 306. [Fused SiLU, multiply and scaled FP8 output](sm90/combination/numeric/fused_silu_fp8.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.combination.numeric.fused_silu_fp8 -->
- [x] 308. [Per-head FP8 KV-cache scaling](sm90/combination/numeric/kv_fp8_per_head.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.combination.numeric.kv_fp8_per_head -->

</details>

<details><summary>combination/reduction (1 / 1)</summary>

- [x] 307. [RMSNorm with two FP8 output scales](sm90/combination/reduction/rmsnorm_multi_scale.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.reduction.rmsnorm_multi_scale -->

</details>

<details><summary>ptx/memory (2 / 2)</summary>

- [x] 313. [Vector BF16x2 reduction store](sm90/ptx/memory/red_bf16_vector.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.memory.red_bf16_vector -->
- [x] 322. [NVLink multicast load-reduce and store](sm90/ptx/memory/multimem_allreduce.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.ptx.memory.multimem_allreduce -->

</details>

<details><summary>combination/async (2 / 2)</summary>

- [x] 314. [Two-stage barrier ring with phase reuse](sm90/combination/async/mbarrier_ring.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.async.mbarrier_ring -->
- [x] 327. [Warp-specialized producer and consumer ring](sm90/combination/async/warp_specialized_pipeline.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.async.warp_specialized_pipeline -->

</details>

<details><summary>combination/matrix (3 / 3)</summary>

- [x] 318. [FP8 attention per-token QK and per-head V scales](sm90/combination/matrix/attention_fp8_scales.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.matrix.attention_fp8_scales -->
- [x] 319. [Probability scaling before FP8 PV multiplication](sm90/combination/matrix/attention_fp8_probability.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.matrix.attention_fp8_probability -->
- [x] 326. [Per-tensor scaled FP8 GEMM epilogue](sm90/combination/matrix/fp8_per_tensor_gemm.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.matrix.fp8_per_tensor_gemm -->

</details>

<details><summary>ptx/warp (1 / 1)</summary>

- [x] 320. [Warp leader election](sm90/ptx/warp/elect_sync.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.warp.elect_sync -->

</details>

<details><summary>combination/histogram (1 / 1)</summary>

- [x] 321. [Distributed shared-memory histogram combine](sm90/combination/histogram/cluster_histogram.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.histogram.cluster_histogram -->

</details>

</details>

<details><summary>Blackwell (0 / 19)</summary>

<details><summary>ptx/numeric (0 / 2)</summary>

- [ ] 328. [Packed FP4 conversion](blackwell/ptx/numeric/cvt_fp4.cu) - `sm_120a`  <!-- lesson: blackwell.ptx.numeric.cvt_fp4 -->
- [ ] 335. [Packed FP32 pair SIMD](blackwell/ptx/numeric/f32x2.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.numeric.f32x2 -->

</details>

<details><summary>ptx/matrix (0 / 6)</summary>

- [ ] 329. [SM120 block-scaled MMA](blackwell/ptx/matrix/mma_block_scaled.cu) - `sm_120a`  <!-- lesson: blackwell.ptx.matrix.mma_block_scaled -->
- [ ] 332. [SM100 Tensor Core MMA](blackwell/ptx/matrix/tcgen05_mma.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.matrix.tcgen05_mma -->
- [ ] 333. [Sub-byte ldmatrix](blackwell/ptx/matrix/ldmatrix_fp4.cu) - `sm_120a`  <!-- lesson: blackwell.ptx.matrix.ldmatrix_fp4 -->
- [ ] 338. [MXFP8 block-scaled MMA](blackwell/ptx/matrix/mma_mxfp8.cu) - `sm_120a`  <!-- lesson: blackwell.ptx.matrix.mma_mxfp8 -->
- [ ] 342. [CTA-pair TCGEN05 MMA](blackwell/ptx/matrix/tcgen05_mma_2cta.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.matrix.tcgen05_mma_2cta -->
- [ ] 343. [MXFP8 x MXFP4 block-scaled MMA](blackwell/ptx/matrix/mma_mxfp8_mxfp4.cu) - `sm_120a`  <!-- lesson: blackwell.ptx.matrix.mma_mxfp8_mxfp4 -->

</details>

<details><summary>ptx/tensor_memory (0 / 4)</summary>

- [ ] 330. [Tensor memory allocation](blackwell/ptx/tensor_memory/tmem_alloc.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tmem_alloc -->
- [ ] 331. [Tensor memory store/load](blackwell/ptx/tensor_memory/tmem_store_load.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tmem_store_load -->
- [ ] 334. [SM100 shared to tensor memory copy](blackwell/ptx/tensor_memory/tcgen05_copy.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tcgen05_copy -->
- [ ] 345. [Wide tensor-memory load shapes](blackwell/ptx/tensor_memory/tmem_wide_load.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.tensor_memory.tmem_wide_load -->

</details>

<details><summary>ptx/memory (0 / 1)</summary>

- [ ] 336. [256-bit aligned global load](blackwell/ptx/memory/ld_global_v8.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.memory.ld_global_v8 -->

</details>

<details><summary>cuda/numeric (0 / 2)</summary>

- [ ] 337. [UE8M0 scale rounding](blackwell/cuda/numeric/e8m0_scale.cu) - `sm_100a`  <!-- lesson: blackwell.cuda.numeric.e8m0_scale -->
- [ ] 344. [CUDA packed float2 multiplication](blackwell/cuda/numeric/float2_mul_intrinsic.cu) - `sm_100a`  <!-- lesson: blackwell.cuda.numeric.float2_mul_intrinsic -->

</details>

<details><summary>ptx/execution (0 / 2)</summary>

- [ ] 339. [Cluster launch cancellation](blackwell/ptx/execution/cluster_launch_control.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.execution.cluster_launch_control -->
- [ ] 340. [Multicast cluster launch cancellation](blackwell/ptx/execution/cluster_launch_multicast.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.execution.cluster_launch_multicast -->

</details>

<details><summary>ptx/tma (0 / 1)</summary>

- [ ] 341. [CTA-pair TMA load](blackwell/ptx/tma/tma_2cta_load.cu) - `sm_100a`  <!-- lesson: blackwell.ptx.tma.tma_2cta_load -->

</details>

<details><summary>combination/numeric (0 / 1)</summary>

- [ ] 346. [MXFP8 block quantization with UE8M0 scale](blackwell/combination/numeric/mxfp8_quant.cu) - `sm_100a`  <!-- lesson: blackwell.combination.numeric.mxfp8_quant -->

</details>

</details>
