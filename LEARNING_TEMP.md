# FA3 学习路线

已学习 111 / 111.

SM80 精选 69 个 (CUDA C++ / API 29 个, PTX 15 个, 组合实验 25 个), 完成后进入 SM90 全部 42 个实验, 共 111 个.

各阶段按原学习编号排列, 保留原编号和编译目标. 初始勾选取自 [LEARNING_ORDER.md](LEARNING_ORDER.md), 此临时清单可手动维护勾选进度.

## SM80 / Ampere (69 / 69)

- [x] 113. [Shared-memory tiled matrix multiplication](sm80/combination/matrix/matmul_tiled.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.matrix.matmul_tiled -->
- [x] 114. [Thread-coarsened matrix multiplication](sm80/combination/matrix/matmul_coarsened.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.matrix.matmul_coarsened -->
- [x] 115. [Coalesced tiled transpose](sm80/combination/memory/transpose_tiled.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.memory.transpose_tiled -->
- [x] 117. [Divergent and converged warp branches](sm80/combination/warp/warp_divergence.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.warp.warp_divergence -->
- [x] 128. [Shared-memory reduction tree](sm80/combination/reduction/block_reduction.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.reduction.block_reduction -->
- [x] 129. [Hierarchical coarsened reduction](sm80/combination/reduction/coarsened_reduction.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.reduction.coarsened_reduction -->
- [x] 130. [Kogge-Stone inclusive scan](sm80/combination/scan/kogge_stone.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.kogge_stone -->
- [x] 132. [Inclusive to exclusive prefix scan](sm80/combination/scan/scan_exclusive.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.scan_exclusive -->
- [x] 133. [Three-phase coarsened scan](sm80/combination/scan/scan_coarsened.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.scan_coarsened -->
- [x] 134. [Multi-block hierarchical prefix scan](sm80/combination/scan/scan_hierarchical.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.scan_hierarchical -->
- [x] 135. [Single-launch cooperative scan](sm80/combination/scan/scan_cooperative.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.scan.scan_cooperative -->
- [x] 139. [Stable radix bit partition](sm80/combination/sorting/radix_partition.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.sorting.radix_partition -->
- [x] 140. [Stable two-bit radix sort](sm80/combination/sorting/radix_sort.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.sorting.radix_sort -->
- [x] 158. [Two-component CUDA vector](sm80/cuda/numeric/float2_vector.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.float2_vector -->
- [x] 159. [Array of structures and structure of arrays](sm80/combination/memory/aos_soa.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.memory.aos_soa -->
- [x] 162. [Double-buffered CUDA streams](sm80/combination/async/stream_pipeline.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.async.stream_pipeline -->
- [x] 164. [Independent device child streams](sm80/cuda/execution/device_fire_forget.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.device_fire_forget -->
- [x] 165. [Warp predicate compaction](sm80/combination/warp/warp_compaction.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.combination.warp.warp_compaction -->
- [x] 166. [Reserve GPU virtual address space](sm80/cuda/memory/vmm_reserve.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.vmm_reserve -->
- [x] 167. [Create physical allocation handle](sm80/cuda/memory/vmm_physical.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.vmm_physical -->
- [x] 168. [Map physical memory into a virtual range](sm80/cuda/memory/vmm_mapping.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.vmm_mapping -->
- [x] 169. [Recursive device function](sm80/cuda/execution/device_recursion.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.device_recursion -->
- [x] 170. [Device heap allocation](sm80/cuda/memory/device_malloc.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.device_malloc -->
- [x] 171. [Device printf](sm80/cuda/execution/device_printf.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.device_printf -->
- [x] 172. [CUDA extended lambda](sm80/cuda/execution/extended_lambda.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.extended_lambda -->
- [x] 173. [Double precision and FP32 spacing](sm80/cuda/numeric/double_precision.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.double_precision -->
- [x] 174. [Double precision atomic sum](sm80/cuda/memory/atomic_add_double.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.atomic_add_double -->
- [x] 180. [Device-created named stream](sm80/cuda/execution/device_named_stream.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.device_named_stream -->
- [x] 181. [Generic device address space](sm80/cuda/memory/generic_pointer.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.generic_pointer -->
- [x] 182. [Device C++ allocation and lifetime](sm80/cuda/execution/device_new_delete.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.device_new_delete -->
- [x] 183. [Device virtual dispatch](sm80/cuda/execution/device_virtual.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.execution.device_virtual -->
- [x] 187. [Shared-memory occupancy limits](sm80/cuda/runtime/occupancy_shared.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.runtime.occupancy_shared -->
- [x] 188. [ex2.approx.ftz.f32](sm80/ptx/numeric/ex2_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.ex2_approx -->
- [x] 189. [lg2.approx.ftz.f32](sm80/ptx/numeric/lg2_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.lg2_approx -->
- [x] 190. [rcp.approx.ftz.f32](sm80/ptx/numeric/rcp_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.rcp_approx -->
- [x] 191. [sqrt.approx.ftz.f32](sm80/ptx/numeric/sqrt_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.sqrt_approx -->
- [x] 192. [rsqrt.approx.ftz.f32](sm80/ptx/numeric/rsqrt_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.rsqrt_approx -->
- [x] 193. [__byte_perm](sm80/cuda/numeric/byte_perm.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.byte_perm -->
- [x] 194. [__ffs](sm80/cuda/numeric/ffs.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.ffs -->
- [x] 195. [__umulhi](sm80/cuda/numeric/umulhi.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.umulhi -->
- [x] 196. [Packed BF16 pair conversion](sm80/cuda/numeric/bfloat162_conversion.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.bfloat162_conversion -->
- [x] 197. [FP16/BF16 bit reinterpretation](sm80/cuda/numeric/low_precision_bitcast.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.numeric.low_precision_bitcast -->
- [x] 198. [atomicOr](sm80/cuda/memory/atomic_or.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.cuda.memory.atomic_or -->
- [x] 201. [Volatile vector global load](sm80/ptx/memory/ld_global_volatile.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.memory.ld_global_volatile -->
- [x] 202. [Cache-global vector load](sm80/ptx/memory/ld_global_cg_vector.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.memory.ld_global_cg_vector -->
- [x] 203. [cp.async source-size zero fill](sm80/ptx/async/cp_async_zero_fill.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.async.cp_async_zero_fill -->
- [x] 204. [System-scope CAS memory ordering](sm80/ptx/synchronization/atom_cas_memory_order.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.synchronization.atom_cas_memory_order -->
- [x] 205. [Stream-ordered allocation](sm80/cuda/runtime/async_alloc.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.runtime.async_alloc -->
- [x] 206. [CUDA pipeline intrinsics](sm80/cuda/async/pipeline_intrinsics.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.async.pipeline_intrinsics -->
- [x] 210. [Multi-warp RMS normalization](sm80/combination/reduction/multiwarp_rmsnorm.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.reduction.multiwarp_rmsnorm -->
- [x] 216. [Stable warp softmax](sm80/combination/reduction/stable_softmax.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.reduction.stable_softmax -->
- [x] 217. [Merge split softmax statistics](sm80/combination/reduction/softmax_merge_stats.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.reduction.softmax_merge_stats -->
- [x] 219. [Philox device RNG](sm80/cuda/numeric/philox_uniform.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.numeric.philox_uniform -->
- [x] 233. [Online softmax with weighted values](sm80/combination/matrix/online_softmax.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.matrix.online_softmax -->
- [x] 235. [Combine split-K attention outputs](sm80/combination/matrix/attention_splitk_combine.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.matrix.attention_splitk_combine -->
- [x] 248. [XOR swizzle for shared-memory tiles](sm80/combination/memory/xor_shared_swizzle.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.memory.xor_shared_swizzle -->
- [x] 252. [Persistent CTA work queue](sm80/combination/execution/persistent_work_queue.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.execution.persistent_work_queue -->
- [x] 261. [cp.async with explicit L2 policy](sm80/ptx/async/cp_async_cache_policy.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.async.cp_async_cache_policy -->
- [x] 262. [4-byte cp.async zero fill](sm80/ptx/async/cp_async_ca_zero_fill.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.async.cp_async_ca_zero_fill -->
- [x] 263. [Runtime named warpgroup barrier](sm80/ptx/synchronization/named_warpgroup_barrier.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.synchronization.named_warpgroup_barrier -->
- [x] 264. [Two-stage cp.async pipeline](sm80/combination/async/cp_async_double_buffer.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.async.cp_async_double_buffer -->
- [x] 265. [Release reduction counter](sm80/ptx/memory/red_release_counter.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.memory.red_release_counter -->
- [x] 266. [Last-arriving CTA reduction](sm80/combination/synchronization/last_cta_reduce.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.synchronization.last_cta_reduce -->
- [x] 280. [Export and import a VMM handle](sm80/cuda/memory/vmm_shareable_handle.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.memory.vmm_shareable_handle -->
- [x] 281. [CUB block exclusive scan](sm80/cuda/scan/cub_block_scan.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.scan.cub_block_scan -->
- [x] 282. [CUB block reduction](sm80/cuda/reduction/cub_block_reduce.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.reduction.cub_block_reduce -->
- [x] 283. [CUB block radix sort key-value](sm80/cuda/sorting/cub_radix_sort.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.cuda.sorting.cub_radix_sort -->
- [x] 284. [PTX predicate selection](sm80/ptx/numeric/selp.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.numeric.selp -->
- [x] 285. [PTX zero-extension conversion](sm80/ptx/numeric/cvt_u64_u32.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.numeric.cvt_u64_u32 -->

## SM90 / Hopper (42 / 42)

- [x] 286. [mbarrier phase parity](sm90/ptx/synchronization/mbarrier_parity.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.synchronization.mbarrier_parity -->
- [x] 287. [stmatrix](sm90/ptx/matrix/stmatrix.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.matrix.stmatrix -->
- [x] 288. [stmatrix transpose](sm90/ptx/matrix/stmatrix_trans.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.matrix.stmatrix_trans -->
- [x] 289. [FP8 conversion](sm90/cuda/numeric/fp8_conversion.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.numeric.fp8_conversion -->
- [x] 290. [FP8 raw conversion](sm90/cuda/numeric/fp8_raw_conversion.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.numeric.fp8_raw_conversion -->
- [x] 291. [Packed FP8 conversion](sm90/cuda/numeric/fp8x2_conversion.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.numeric.fp8x2_conversion -->
- [x] 292. [Thread block cluster](sm90/cuda/cluster/cluster_group.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.cluster.cluster_group -->
- [x] 293. [Bulk global to shared copy](sm90/ptx/async/bulk_load.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.async.bulk_load -->
- [x] 294. [Bulk shared to global copy](sm90/ptx/async/bulk_store.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.async.bulk_store -->
- [x] 295. [Tensor map descriptor](sm90/cuda/tma/tensor_map.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.tma.tensor_map -->
- [x] 296. [Tensor map load](sm90/ptx/tma/tma_load.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.tma.tma_load -->
- [x] 297. [Tensor map store](sm90/ptx/tma/tma_store.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.tma.tma_store -->
- [x] 298. [WGMMA shared/shared](sm90/ptx/matrix/wgmma_ss.cu) - `sm_90a` 12-26 01:10 <!-- lesson: sm90.ptx.matrix.wgmma_ss -->
- [x] 299. [WGMMA register/shared](sm90/ptx/matrix/wgmma_rs.cu) - `sm_90a` 12-26 01:10 <!-- lesson: sm90.ptx.matrix.wgmma_rs -->
- [x] 300. [Warpgroup register budget](sm90/ptx/execution/setmaxnreg.cu) - `sm_90a` 12-26 01:10 <!-- lesson: sm90.ptx.execution.setmaxnreg -->
- [x] 301. [Driver entry point lookup](sm90/cuda/runtime/driver_entry_point.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.runtime.driver_entry_point -->
- [x] 302. [Packed FP8 x4 conversion](sm90/cuda/numeric/fp8x4_conversion.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.numeric.fp8x4_conversion -->
- [x] 303. [Programmatic dependent launch](sm90/cuda/runtime/programmatic_launch.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.runtime.programmatic_launch -->
- [x] 304. [Half-warp FP8 block quantization](sm90/combination/numeric/fp8_block_quant.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.combination.numeric.fp8_block_quant -->
- [x] 305. [Scaled FP8 vector body plus scalar tail](sm90/combination/numeric/fp8_scale_tail.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.combination.numeric.fp8_scale_tail -->
- [x] 306. [Fused SiLU, multiply and scaled FP8 output](sm90/combination/numeric/fused_silu_fp8.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.combination.numeric.fused_silu_fp8 -->
- [x] 307. [RMSNorm with two FP8 output scales](sm90/combination/reduction/rmsnorm_multi_scale.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.reduction.rmsnorm_multi_scale -->
- [x] 308. [Per-head FP8 KV-cache scaling](sm90/combination/numeric/kv_fp8_per_head.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.combination.numeric.kv_fp8_per_head -->
- [x] 309. [Nonblocking mbarrier.test_wait parity](sm90/ptx/synchronization/mbarrier_test_parity.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.synchronization.mbarrier_test_parity -->
- [x] 310. [Remote cluster mbarrier arrival](sm90/ptx/synchronization/cluster_barrier_remote.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.ptx.synchronization.cluster_barrier_remote -->
- [x] 311. [Remote cluster mbarrier transaction](sm90/ptx/synchronization/cluster_barrier_tx.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.ptx.synchronization.cluster_barrier_tx -->
- [x] 312. [Async proxy fence for global data](sm90/ptx/async/fence_proxy_global.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.ptx.async.fence_proxy_global -->
- [x] 313. [Vector BF16x2 reduction store](sm90/ptx/memory/red_bf16_vector.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.memory.red_bf16_vector -->
- [x] 314. [Two-stage barrier ring with phase reuse](sm90/combination/async/mbarrier_ring.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.async.mbarrier_ring -->
- [x] 315. [Device-side tensor map update](sm90/ptx/tma/tensormap_replace.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.tma.tensormap_replace -->
- [x] 316. [WGMMA e4m3.e4m3](sm90/ptx/matrix/wgmma_fp8_ss.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.matrix.wgmma_fp8_ss -->
- [x] 317. [WGMMA bf16.bf16](sm90/ptx/matrix/wgmma_bf16_ss.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.matrix.wgmma_bf16_ss -->
- [x] 318. [FP8 attention per-token QK and per-head V scales](sm90/combination/matrix/attention_fp8_scales.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.matrix.attention_fp8_scales -->
- [x] 319. [Probability scaling before FP8 PV multiplication](sm90/combination/matrix/attention_fp8_probability.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.matrix.attention_fp8_probability -->
- [x] 320. [Warp leader election](sm90/ptx/warp/elect_sync.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.warp.elect_sync -->
- [x] 321. [Distributed shared-memory histogram combine](sm90/combination/histogram/cluster_histogram.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.histogram.cluster_histogram -->
- [x] 322. [NVLink multicast load-reduce and store](sm90/ptx/memory/multimem_allreduce.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.ptx.memory.multimem_allreduce -->
- [x] 323. [Runtime cluster launch attribute](sm90/cuda/runtime/cluster_launch_attribute.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.runtime.cluster_launch_attribute -->
- [x] 324. [Register/shared WGMMA e4m3.e4m3](sm90/ptx/matrix/wgmma_fp8_rs.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.matrix.wgmma_fp8_rs -->
- [x] 325. [Register/shared WGMMA bf16.bf16](sm90/ptx/matrix/wgmma_bf16_rs.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.matrix.wgmma_bf16_rs -->
- [x] 326. [Per-tensor scaled FP8 GEMM epilogue](sm90/combination/matrix/fp8_per_tensor_gemm.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.matrix.fp8_per_tensor_gemm -->
- [x] 327. [Warp-specialized producer and consumer ring](sm90/combination/async/warp_specialized_pipeline.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.async.warp_specialized_pipeline -->
