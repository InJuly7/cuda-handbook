# PMPP 第四版学习目录

共 555 个 PDF 物理页, 关联 133 个 SM80 实验, 其中新增 108 个.

页码按所提供 PDF 的物理页(从 1 开始), 与印刷页码可能不同.
这里的链接与全书 [学习进度](LEARNING.md) 共用同一份 demo.

兼容范围为 SM80 可用的 CUDA C++, 运行时, 驱动 API 和组合模式.书中已废弃的设备端 cudaDeviceSynchronize, 多设备 cooperative launch 等不建立实验.历史架构背景, 外部 MPI/cuDNN 接口只作知识定位. [CDP2](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/dynamic-parallelism.html) - [CUDA 13.0 Release Notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html)

完整章节内的连续页段在下方列出. concept 表示原理与相关可运行实验,context 表示前置背景, 外部库, 习题导航或索引.

## 前置内容

- **PDF 1-25** - 封面, 版权, 目录, 序言与致谢 (context)
  - 导航与出版信息
## 第 1 章

- **PDF 26-31** - 异构计算, CPU 延迟与 GPU 吞吐的设计取向 (concept)
  - [Vector addition over a partial final block](sm80/combination/execution/vector_add.cu) - [Thread and block indices](sm80/cuda/execution/thread_index.cu)
- **PDF 32-37** - 并行加速, 串行比例, Amdahl 定律和数值正确性 (concept)
  - [Shared-memory reduction tree](sm80/combination/reduction/block_reduction.cu) - [Floating-point addition order](sm80/combination/numeric/fp_order.cu)
- **PDF 38-45** - CUDA 与其他并行接口, 学习目标和参考文献 (context)
  - [Vector addition over a partial final block](sm80/combination/execution/vector_add.cu)
  - OpenMP, MPI, OpenCL 等外部接口不作为 CUDA 原语课程
## 第 2 章

- **PDF 46-53** - 数据并行, 向量加法, 主机与设备程序结构 (lesson)
  - [Vector addition over a partial final block](sm80/combination/execution/vector_add.cu) - [Independent pixel conversion](sm80/combination/image/grayscale.cu) - [Host/device/kernel function qualifiers](sm80/cuda/execution/function_qualifiers.cu)
- **PDF 54-58** - 设备分配, 双向拷贝, 运行时错误处理 (lesson)
  - [Device allocation and free](sm80/cuda/runtime/malloc.cu) - [Host and device copies](sm80/cuda/runtime/memcpy.cu) - [Runtime error state](sm80/cuda/runtime/last_error.cu)
- **PDF 59-64** - 线程索引, 核函数限定符, 启动与边界检查 (lesson)
  - [Thread and block indices](sm80/cuda/execution/thread_index.cu) - [Host/device/kernel function qualifiers](sm80/cuda/execution/function_qualifiers.cu) - [Bounds checked launch](sm80/combination/execution/predicated_tail.cu) - [Vector addition over a partial final block](sm80/combination/execution/vector_add.cu) - [Grid-stride loop](sm80/combination/execution/grid_stride.cu)
- **PDF 65-69** - nvcc 编译, 独立核函数, 习题 (lesson)
  - [Device synchronization](sm80/cuda/runtime/device_synchronize.cu) - [Vector addition over a partial final block](sm80/combination/execution/vector_add.cu) - [Bounds checked launch](sm80/combination/execution/predicated_tail.cu) - [Grid-stride loop](sm80/combination/execution/grid_stride.cu)
  - 编译参数与代码验证见运行工具
## 第 3 章

- **PDF 70-75** - 多维 block/grid, 线性线程索引 (lesson)
  - [Multidimensional launches](sm80/cuda/execution/dim3.cu) - [Thread and block indices](sm80/cuda/execution/thread_index.cu) - [Linearization of multidimensional lanes](sm80/combination/execution/warp_linearization.cu) - [Independent pixel conversion](sm80/combination/image/grayscale.cu)
- **PDF 76-80** - 行主序, 二维数据映射, 向上取整和边缘线程 (lesson)
  - [Independent pixel conversion](sm80/combination/image/grayscale.cu) - [Bounds checked launch](sm80/combination/execution/predicated_tail.cu) - [Multidimensional launches](sm80/cuda/execution/dim3.cu)
- **PDF 81-84** - 邻域图像模糊和边界计数 (lesson)
  - [Neighborhood average with boundary checks](sm80/combination/image/image_blur.cu)
- **PDF 85-91** - 矩阵乘积, 输出映射及习题 (lesson)
  - [One thread per matrix output](sm80/combination/matrix/matmul_naive.cu)
## 第 4 章

- **PDF 92-93** - SM 组织和硬件执行模型 (concept)
  - [Device properties](sm80/cuda/runtime/device_properties.cu) - [Active blocks per multiprocessor](sm80/cuda/runtime/occupancy.cu)
- **PDF 94-97** - 块内 barrier, 块间独立, 可扩展性 (lesson)
  - [Block synchronization](sm80/cuda/synchronization/syncthreads.cu) - [Cooperative grid synchronization](sm80/cuda/synchronization/cooperative_grid.cu) - [Linearization of multidimensional lanes](sm80/combination/execution/warp_linearization.cu)
- **PDF 98-101** - warp 划分, 线程线性化和 SIMD/SIMT (lesson)
  - [Warp size](sm80/cuda/execution/warp_size.cu) - [PTX lane index](sm80/ptx/execution/laneid.cu) - [Linearization of multidimensional lanes](sm80/combination/execution/warp_linearization.cu)
- **PDF 102-105** - 控制流分歧, 同步参与条件, warp 内通信 (lesson)
  - [Divergent and converged warp branches](sm80/combination/warp/warp_divergence.cu) - [Warp synchronization](sm80/cuda/synchronization/syncwarp.cu) - [Active warp lanes](sm80/cuda/warp/active_mask.cu)
- **PDF 106-109** - warp 调度, 延迟隐藏, 资源限制与 occupancy (concept)
  - [Active blocks per multiprocessor](sm80/cuda/runtime/occupancy.cu) - [Shared-memory occupancy limits](sm80/cuda/runtime/occupancy_shared.cu)
- **PDF 110-115** - 设备属性查询, 资源限制与习题 (lesson)
  - [Device properties](sm80/cuda/runtime/device_properties.cu) - [Active blocks per multiprocessor](sm80/cuda/runtime/occupancy.cu)
## 第 5 章

- **PDF 116-118** - 运算强度, 全局访存与数据复用 (concept)
  - [One thread per matrix output](sm80/combination/matrix/matmul_naive.cu) - [Shared-memory tiled matrix multiplication](sm80/combination/matrix/matmul_tiled.cu)
- **PDF 119-125** - 全局, 共享, 常量, 线程私有存储和限定符 (lesson)
  - [Device allocation and free](sm80/cuda/runtime/malloc.cu) - [Shared memory](sm80/cuda/memory/shared_memory.cu) - [Automatic thread-private variables](sm80/cuda/memory/thread_private.cu) - [Device global symbol](sm80/cuda/memory/device_symbol.cu) - [Constant memory](sm80/cuda/memory/constant_memory.cu) - [Generic device address space](sm80/cuda/memory/generic_pointer.cu)
- **PDF 126-129** - 共享内存分块复用 (lesson)
  - [Shared-memory tiled matrix multiplication](sm80/combination/matrix/matmul_tiled.cu)
- **PDF 130-134** - 共享内存矩阵乘积的两次同步 (lesson)
  - [Shared-memory tiled matrix multiplication](sm80/combination/matrix/matmul_tiled.cu) - [Block synchronization](sm80/cuda/synchronization/syncthreads.cu)
- **PDF 135-137** - 不整除的矩阵维度, 补零和边界保护 (lesson)
  - [Shared-memory tiled matrix multiplication](sm80/combination/matrix/matmul_tiled.cu) - [Bounds checked launch](sm80/combination/execution/predicated_tail.cu)
- **PDF 138-144** - 动态共享内存, 寄存器和 occupancy, 习题 (lesson)
  - [Dynamic shared memory](sm80/cuda/memory/dynamic_shared.cu) - [Shared-memory occupancy limits](sm80/cuda/runtime/occupancy_shared.cu) - [Shared-memory tiled matrix multiplication](sm80/combination/matrix/matmul_tiled.cu)
## 第 6 章

- **PDF 145-154** - 合并访存, 行主序与角转置 (lesson)
  - [Coalesced tiled transpose](sm80/combination/memory/transpose_tiled.cu) - [Vectorized memory access](sm80/cuda/memory/vector_load.cu)
- **PDF 155-159** - DRAM burst, bank/channel, 内存并行度与延迟隐藏 (concept)
  - [Coalesced tiled transpose](sm80/combination/memory/transpose_tiled.cu) - [Shared-memory occupancy limits](sm80/cuda/runtime/occupancy_shared.cu)
  - 物理 DRAM 地址到 bank/channel 的映射不作固定断言
- **PDF 160-163** - 线程粗化, 寄存器复用 (lesson)
  - [Thread-coarsened matrix multiplication](sm80/combination/matrix/matmul_coarsened.cu) - [Grid-stride loop](sm80/combination/execution/grid_stride.cu)
- **PDF 164-169** - 优化检查, 瓶颈定位与算术强度 (concept)
  - [Thread-coarsened matrix multiplication](sm80/combination/matrix/matmul_coarsened.cu) - [Shared-memory occupancy limits](sm80/cuda/runtime/occupancy_shared.cu) - [Coalesced tiled transpose](sm80/combination/memory/transpose_tiled.cu)
## 第 7 章

- **PDF 170-174** - 卷积窗口, 边界与补零 (lesson)
  - [Direct convolution with zero padding](sm80/combination/image/convolution_direct.cu)
- **PDF 175-177** - 直接并行卷积 (lesson)
  - [Direct convolution with zero padding](sm80/combination/image/convolution_direct.cu)
- **PDF 178-181** - 常量内存, 符号拷贝, cache 层级 (lesson)
  - [Constant memory](sm80/cuda/memory/constant_memory.cu) - [convolution constant](sm80/combination/image/convolution_constant.cu)
- **PDF 182-186** - 共享分块, halo 与同步 (lesson)
  - [convolution halo](sm80/combination/image/convolution_halo.cu)
- **PDF 187-190** - 共享内部数据和缓存 halo, 复习 (lesson)
  - [convolution cached halo](sm80/combination/image/convolution_cached_halo.cu) - [convolution halo](sm80/combination/image/convolution_halo.cu)
## 第 8 章

- **PDF 191-195** - 规则网格, 1D/2D/3D stencil 和边界 (lesson)
  - [Seven-point 3D stencil](sm80/combination/stencil/stencil_3d.cu) - [Neighborhood average with boundary checks](sm80/combination/image/image_blur.cu)
- **PDF 196-200** - 三维 stencil 与共享平面 (lesson)
  - [Seven-point 3D stencil](sm80/combination/stencil/stencil_3d.cu) - [Shared-memory stencil plane](sm80/combination/stencil/stencil_shared_plane.cu)
- **PDF 201-207** - z 方向粗化, 寄存器滚动复用 (lesson)
  - [Rolling stencil register tile](sm80/combination/stencil/stencil_register_rolling.cu)
## 第 9 章

- **PDF 208-213** - 直方图, 竞争条件与原子计数 (lesson)
  - [atomicAdd](sm80/cuda/memory/atomic_add.cu) - [histogram global](sm80/combination/histogram/histogram_global.cu)
- **PDF 214-216** - 原子操作, 冲突和吞吐 (lesson)
  - [histogram global](sm80/combination/histogram/histogram_global.cu) - [atomicAdd](sm80/cuda/memory/atomic_add.cu) - [Double precision atomic sum](sm80/cuda/memory/atomic_add_double.cu)
- **PDF 217-219** - 私有计数与原子合并 (lesson)
  - [histogram private](sm80/combination/histogram/histogram_private.cu)
- **PDF 220-224** - 连续/交错粗化和局部合并 (lesson)
  - [histogram private](sm80/combination/histogram/histogram_private.cu) - [histogram aggregate](sm80/combination/histogram/histogram_aggregate.cu) - [Grid-stride loop](sm80/combination/execution/grid_stride.cu)
- **PDF 225-227** - 复习和习题 (lesson)
  - [histogram global](sm80/combination/histogram/histogram_global.cu) - [histogram private](sm80/combination/histogram/histogram_private.cu) - [histogram aggregate](sm80/combination/histogram/histogram_aggregate.cu)
## 第 10 章

- **PDF 228-233** - 结合运算, 单位元与归约树 (lesson)
  - [Shared-memory reduction tree](sm80/combination/reduction/block_reduction.cu) - [Warp shuffle reduction](sm80/combination/warp/warp_reduce.cu)
- **PDF 234-241** - 归约线程分配, 分歧与访存模式 (lesson)
  - [Shared-memory reduction tree](sm80/combination/reduction/block_reduction.cu) - [Divergent and converged warp branches](sm80/combination/warp/warp_divergence.cu)
- **PDF 242-244** - 共享内存与多块分层归约 (lesson)
  - [Shared-memory reduction tree](sm80/combination/reduction/block_reduction.cu) - [Hierarchical coarsened reduction](sm80/combination/reduction/coarsened_reduction.cu)
- **PDF 245-250** - 线程粗化与任意长度, 复习 (lesson)
  - [Hierarchical coarsened reduction](sm80/combination/reduction/coarsened_reduction.cu)
## 第 11 章

- **PDF 251-259** - inclusive/exclusive scan, Kogge-Stone (lesson)
  - [Kogge-Stone inclusive scan](sm80/combination/scan/kogge_stone.cu) - [Inclusive to exclusive prefix scan](sm80/combination/scan/scan_exclusive.cu)
- **PDF 260-266** - 工作量与 Brent-Kung 前缀树 (lesson)
  - [Brent-Kung work-efficient inclusive scan](sm80/combination/scan/brent_kung.cu) - [Kogge-Stone inclusive scan](sm80/combination/scan/kogge_stone.cu) - [Inclusive to exclusive prefix scan](sm80/combination/scan/scan_exclusive.cu)
- **PDF 267-271** - 局部粗化与多块分层 scan (lesson)
  - [Three-phase coarsened scan](sm80/combination/scan/scan_coarsened.cu) - [Multi-block hierarchical prefix scan](sm80/combination/scan/scan_hierarchical.cu) - [Brent-Kung work-efficient inclusive scan](sm80/combination/scan/brent_kung.cu)
- **PDF 272-275** - 相邻块前缀发布, 单次启动扫描 (lesson)
  - [Adjacent-block single-pass scan](sm80/combination/scan/scan_adjacent.cu) - [Single-launch cooperative scan](sm80/combination/scan/scan_cooperative.cu) - [Device fence with atomic publication](sm80/cuda/synchronization/threadfence.cu)
  - 使用 cooperative launch 保证驻留条件, release/acquire 原子发布替代仅依赖旧式 volatile 的写法
- **PDF 276-277** - 复习, 习题与参考 (lesson)
  - [Inclusive to exclusive prefix scan](sm80/combination/scan/scan_exclusive.cu) - [Multi-block hierarchical prefix scan](sm80/combination/scan/scan_hierarchical.cu)
## 第 12 章

- **PDF 278-280** - 有序流的稳定合并 (lesson)
  - [Stable parallel merge using co-rank](sm80/combination/sorting/merge_corank.cu)
- **PDF 281-287** - co-rank 的边界, 不等式与二分 (lesson)
  - [Stable parallel merge using co-rank](sm80/combination/sorting/merge_corank.cu)
- **PDF 288-296** - 并行输出分段, 共享分块合并 (lesson)
  - [Stable parallel merge using co-rank](sm80/combination/sorting/merge_corank.cu) - [Tiled shared-memory merge](sm80/combination/sorting/merge_tiled.cu)
- **PDF 297-304** - 循环缓冲保留未消费数据, 粗化与复习 (lesson)
  - [Circular shared-memory merge buffers](sm80/combination/sorting/merge_ring_buffer.cu) - [Circular merge with retained inputs](sm80/combination/sorting/merge_ring_refill.cu)
## 第 13 章

- **PDF 305-311** - 稳定 radix partition, 前缀排名 (lesson)
  - [Stable radix bit partition](sm80/combination/sorting/radix_partition.cu) - [Stable two-bit radix sort](sm80/combination/sorting/radix_sort.cu)
- **PDF 312-317** - 多位 radix, 共享重排和粗化 (lesson)
  - [Stable two-bit radix sort](sm80/combination/sorting/radix_sort.cu) - [Two records per lane in radix sort](sm80/combination/sorting/radix_coarsened.cu)
- **PDF 318-322** - 多层 merge sort 与排序比较 (lesson)
  - [Parallel bottom-up merge sort](sm80/combination/sorting/merge_sort.cu) - [Stable two-bit radix sort](sm80/combination/sorting/radix_sort.cu) - [Two records per lane in radix sort](sm80/combination/sorting/radix_coarsened.cu)
## 第 14 章

- **PDF 323-328** - 稀疏 COO 格式及原子累加 (lesson)
  - [COO sparse matrix-vector multiply](sm80/combination/sparse/spmv_coo.cu)
- **PDF 329-331** - CSR 行偏移及线程私有累加 (lesson)
  - [CSR sparse matrix-vector multiply](sm80/combination/sparse/spmv_csr.cu)
- **PDF 332-335** - ELL padding 和交错存储 (lesson)
  - [ELL sparse matrix-vector multiply](sm80/combination/sparse/spmv_ell.cu)
- **PDF 336-337** - ELL-COO 混合格式 (lesson)
  - [Hybrid ELL-COO sparse multiply](sm80/combination/sparse/spmv_hybrid.cu) - [Jagged diagonal sparse multiply](sm80/combination/sparse/spmv_jds.cu)
- **PDF 338-341** - JDS 行重排, 减小分歧与复习 (lesson)
  - [Jagged diagonal sparse multiply](sm80/combination/sparse/spmv_jds.cu)
## 第 15 章

- **PDF 342-348** - CSR/CSC/COO 邻接表示与 BFS 层数 (lesson)
  - [CSR sparse matrix-vector multiply](sm80/combination/sparse/spmv_csr.cu) - [BFS vertex push](sm80/combination/graph/bfs_vertex_push.cu) - [BFS vertex pull](sm80/combination/graph/bfs_vertex_pull.cu) - [BFS edge](sm80/combination/graph/bfs_edge.cu)
- **PDF 349-353** - 顶点 push/pull (lesson)
  - [BFS vertex push](sm80/combination/graph/bfs_vertex_push.cu) - [BFS vertex pull](sm80/combination/graph/bfs_vertex_pull.cu)
- **PDF 354-355** - 边并行 BFS (lesson)
  - [BFS edge](sm80/combination/graph/bfs_edge.cu)
- **PDF 356-358** - frontier 与原子发现/分配 (lesson)
  - [BFS frontier compaction](sm80/combination/graph/bfs_frontier.cu)
- **PDF 359-365** - frontier 私有化及小 frontier 多层调度 (lesson)
  - [BFS shared frontier privatization](sm80/combination/graph/bfs_private_frontier.cu) - [Cooperative grid synchronization](sm80/cuda/synchronization/cooperative_grid.cu) - [BFS frontier compaction](sm80/combination/graph/bfs_frontier.cu)
## 第 16 章

- **PDF 366-376** - 神经网络背景及点积计算 (concept)
  - [One thread per matrix output](sm80/combination/matrix/matmul_naive.cu) - [Floating-point addition order](sm80/combination/numeric/fp_order.cu)
- **PDF 377-386** - 卷积, 池化, 梯度与批维度 (lesson)
  - [Pooling and activation](sm80/combination/image/pooling_activation.cu) - [Batched multichannel convolution](sm80/combination/image/cnn_forward.cu) - [Convolution input and filter gradients](sm80/combination/image/convolution_gradients.cu)
- **PDF 387-389** - CUDA 多维 CNN 前向 (lesson)
  - [Batched multichannel convolution](sm80/combination/image/cnn_forward.cu) - [Multidimensional launches](sm80/cuda/execution/dim3.cu)
- **PDF 390-395** - im2col 到 GEMM 的转换 (lesson)
  - [Convolution lowering to GEMM](sm80/combination/matrix/im2col_gemm.cu) - [Shared-memory tiled matrix multiplication](sm80/combination/matrix/matmul_tiled.cu)
- **PDF 396-400** - 外部 cuDNN 库及总结 (context)
  - [Batched multichannel convolution](sm80/combination/image/cnn_forward.cu) - [Convolution lowering to GEMM](sm80/combination/matrix/im2col_gemm.cu)
  - cuDNN API 属于库级范围; 本手册覆盖底层 CUDA 模式
## 第 17 章

- **PDF 401-405** - MRI 数学与重建背景 (context)
  - [Hoist reusable work across kernels](sm80/combination/algorithms/loop_fission.cu)
- **PDF 406-414** - 循环分裂, 交换, scatter/gather 和线程私有累加 (lesson)
  - [Hoist reusable work across kernels](sm80/combination/algorithms/loop_fission.cu) - [Scatter versus gather](sm80/combination/algorithms/scatter_gather.cu) - [Automatic thread-private variables](sm80/cuda/memory/thread_private.cu)
- **PDF 415-418** - 常量内存分批, AoS/SoA 布局 (lesson)
  - [Chunked constant-memory staging](sm80/combination/memory/constant_chunking.cu) - [Array of structures and structure of arrays](sm80/combination/memory/aos_soa.cu) - [Constant memory](sm80/cuda/memory/constant_memory.cu) - [Two-component CUDA vector](sm80/cuda/numeric/float2_vector.cu)
- **PDF 419-424** - 快速三角函数与误差验证 (lesson)
  - [__sinf](sm80/cuda/numeric/sinf.cu) - [__cosf](sm80/cuda/numeric/cosf.cu) - [Fused versus separately rounded operations](sm80/combination/numeric/fma_rounding.cu) - [Hoist reusable work across kernels](sm80/combination/algorithms/loop_fission.cu) - [rsqrtf](sm80/cuda/numeric/rsqrtf.cu) - [sqrtf](sm80/cuda/numeric/sqrtf.cu)
## 第 18 章

- **PDF 425-431** - 距离求值, scatter/gather (lesson)
  - [Scatter versus gather](sm80/combination/algorithms/scatter_gather.cu) - [rsqrtf](sm80/cuda/numeric/rsqrtf.cu) - [sqrtf](sm80/cuda/numeric/sqrtf.cu) - [__sinf](sm80/cuda/numeric/sinf.cu) - [__cosf](sm80/cuda/numeric/cosf.cu)
- **PDF 432-435** - 线程粗化与访存合并 (lesson)
  - [Grid-stride loop](sm80/combination/execution/grid_stride.cu) - [Thread-coarsened matrix multiplication](sm80/combination/matrix/matmul_coarsened.cu) - [Coalesced tiled transpose](sm80/combination/memory/transpose_tiled.cu) - [Cutoff neighborhood binning](sm80/combination/algorithms/cutoff_binning.cu)
- **PDF 436-441** - 截断半径, 空间 binning 和复习 (lesson)
  - [Cutoff neighborhood binning](sm80/combination/algorithms/cutoff_binning.cu)
## 第 19 章

- **PDF 442-448** - 正确性, 可扩展性, 算法选择, 资源成本 (concept)
  - [Hierarchical coarsened reduction](sm80/combination/reduction/coarsened_reduction.cu) - [Cutoff neighborhood binning](sm80/combination/algorithms/cutoff_binning.cu)
- **PDF 449-455** - 输入中心/输出中心分解, 计算思维 (concept)
  - [Scatter versus gather](sm80/combination/algorithms/scatter_gather.cu) - [BFS vertex push](sm80/combination/graph/bfs_vertex_push.cu) - [BFS vertex pull](sm80/combination/graph/bfs_vertex_pull.cu)
## 第 20 章

- **PDF 456-459** - 异构节点, halo 交换与多进程背景 (concept)
  - [Seven-point 3D stencil](sm80/combination/stencil/stencil_3d.cu) - [Double-buffered CUDA streams](sm80/combination/async/stream_pipeline.cu) - [Peer-access capability](sm80/cuda/runtime/peer_access_query.cu)
- **PDF 460-468** - MPI 初始化, 点对点通信与节点间数据交换 (context)
  - [Device selection](sm80/cuda/runtime/get_device.cu) - [Host and device copies](sm80/cuda/runtime/memcpy.cu) - [Seven-point 3D stencil](sm80/combination/stencil/stencil_3d.cu)
  - MPI API 属于外部通信库; 本地 GPU 仅验证 CUDA 侧操作
- **PDF 469-476** - pinned 内存, 异步拷贝, 流有序与通信计算重叠 (lesson)
  - [Page-locked host allocation](sm80/cuda/runtime/pinned_host_alloc.cu) - [Stream lifecycle and synchronization](sm80/cuda/runtime/stream.cu) - [Non-blocking stream](sm80/cuda/runtime/stream_flags.cu) - [Cross-stream event dependency](sm80/cuda/runtime/stream_wait_event.cu) - [Double-buffered CUDA streams](sm80/combination/async/stream_pipeline.cu)
- **PDF 477-480** - MPI collective, CUDA-aware MPI 与总结 (context)
  - [Peer-access capability](sm80/cuda/runtime/peer_access_query.cu) - [Double-buffered CUDA streams](sm80/combination/async/stream_pipeline.cu)
  - MPI collective 和多 GPU 直接交换需要额外运行环境, 不作为单卡已验证内容
## 第 21 章

- **PDF 481-483** - 数据依赖的嵌套网格 (lesson)
  - [Device-side kernel launch](sm80/cuda/execution/device_launch.cu) - [Adaptive child grid sizes](sm80/combination/execution/adaptive_child_grid.cu)
- **PDF 484-486** - 设备侧启动, 父子层次与完成条件 (lesson)
  - [Device-side kernel launch](sm80/cuda/execution/device_launch.cu) - [CDP2 tail launch](sm80/cuda/execution/device_tail_launch.cu) - [Independent device child streams](sm80/cuda/execution/device_fire_forget.cu) - [Device-created named stream](sm80/cuda/execution/device_named_stream.cu)
  - 使用 CDP2; 不用设备端 cudaDeviceSynchronize
- **PDF 487-489** - 不同规模的子任务 (lesson)
  - [Adaptive child grid sizes](sm80/combination/execution/adaptive_child_grid.cu) - [Device-created named stream](sm80/cuda/execution/device_named_stream.cu) - [Device-side kernel launch](sm80/cuda/execution/device_launch.cu) - [Recursive device work decomposition](sm80/combination/execution/recursive_device_launch.cu)
- **PDF 490-495** - 递归分解, 四向分区, 私有计数, 扫描与 scatter (lesson)
  - [Recursive device work decomposition](sm80/combination/execution/recursive_device_launch.cu) - [Four-way spatial partition](sm80/combination/algorithms/quadrant_partition.cu) - [Warp predicate compaction](sm80/combination/warp/warp_compaction.cu) - [Two-component CUDA vector](sm80/cuda/numeric/float2_vector.cu) - [Population count](sm80/cuda/numeric/popc.cu) - [Count leading zero bits](sm80/cuda/numeric/clz.cu)
- **PDF 496-500** - 父子可见性, 启动池, 命名流和嵌套限制 (lesson)
  - [CDP2 tail launch](sm80/cuda/execution/device_tail_launch.cu) - [Device launch pool limit](sm80/cuda/runtime/pending_launch_limit.cu) - [Device-created named stream](sm80/cuda/execution/device_named_stream.cu) - [Independent device child streams](sm80/cuda/execution/device_fire_forget.cu)
  - 已废弃的设备端显式同步及同步深度限制不作为课程
- **PDF 501-503** - 点结构, 边界, 设备函数与附录 (lesson)
  - [Two-component CUDA vector](sm80/cuda/numeric/float2_vector.cu) - [Array of structures and structure of arrays](sm80/combination/memory/aos_soa.cu) - [Host/device/kernel function qualifiers](sm80/cuda/execution/function_qualifiers.cu) - [Device inline function](sm80/cuda/execution/forceinline.cu) - [Four-way spatial partition](sm80/combination/algorithms/quadrant_partition.cu)
## 第 22 章

- **PDF 504-508** - 主机设备交互, 映射 host 内存, UVA, managed memory (lesson)
  - [Mapped host memory](sm80/cuda/memory/mapped_host_memory.cu) - [Unified virtual addresses](sm80/cuda/runtime/unified_addressing.cu) - [Managed memory](sm80/cuda/memory/managed_memory.cu) - [Managed global symbol](sm80/cuda/memory/managed_symbol.cu) - [Peer-access capability](sm80/cuda/runtime/peer_access_query.cu)
  - peer capability 查询经过单卡运行, 实际 P2P 数据路径需要多 GPU
- **PDF 509-510** - 统一内存迁移, 虚拟地址保留/物理分配/映射 (lesson)
  - [Managed memory](sm80/cuda/memory/managed_memory.cu) - [Reserve GPU virtual address space](sm80/cuda/memory/vmm_reserve.cu) - [Create physical allocation handle](sm80/cuda/memory/vmm_physical.cu) - [Map physical memory into a virtual range](sm80/cuda/memory/vmm_mapping.cu) - [Managed global symbol](sm80/cuda/memory/managed_symbol.cu)
- **PDF 511-512** - 设备递归, 虚函数, 动态内存, printf, lambda, 并发流 (lesson)
  - [Recursive device function](sm80/cuda/execution/device_recursion.cu) - [Device heap allocation](sm80/cuda/memory/device_malloc.cu) - [Device printf](sm80/cuda/execution/device_printf.cu) - [Device virtual dispatch](sm80/cuda/execution/device_virtual.cu) - [CUDA extended lambda](sm80/cuda/execution/extended_lambda.cu) - [Stream priorities](sm80/cuda/runtime/stream_priority.cu) - [Double-buffered CUDA streams](sm80/combination/async/stream_pipeline.cu) - [Non-blocking stream](sm80/cuda/runtime/stream_flags.cu) - [Cross-stream event dependency](sm80/cuda/runtime/stream_wait_event.cu)
- **PDF 513-514** - cooperative kernel, 精度, Tensor Core 吞吐 (lesson)
  - [Cooperative grid synchronization](sm80/cuda/synchronization/cooperative_grid.cu) - [Cooperative tile partition](sm80/cuda/warp/tiled_partition.cu) - [Double precision and FP32 spacing](sm80/cuda/numeric/double_precision.cu) - [half conversion](sm80/cuda/numeric/half_conversion.cu) - [mma.sync f32 accumulator](sm80/ptx/matrix/mma_sync_f32.cu) - [Cooperative thread block](sm80/cuda/synchronization/cooperative_block.cu) - [Double precision atomic sum](sm80/cuda/memory/atomic_add_double.cu)
  - cudaLaunchCooperativeKernelMultiDevice 已从 CUDA 13 移除; 保留单 GPU cooperative launch
- **PDF 515-518** - 原子增强, 统一地址空间, C++ 与关键路径 profiling (concept)
  - [Double precision atomic sum](sm80/cuda/memory/atomic_add_double.cu) - [Generic device address space](sm80/cuda/memory/generic_pointer.cu) - [Device C++ allocation and lifetime](sm80/cuda/execution/device_new_delete.cu) - [Device virtual dispatch](sm80/cuda/execution/device_virtual.cu) - [Double-buffered CUDA streams](sm80/combination/async/stream_pipeline.cu)
  - 旧版 Visual Profiler 和非 CUDA 语言接口不作为原语; 现代 profiling 属于工具使用
## 第 23 章

- **PDF 519-522** - 回顾架构演进, 可扩展编程与正确性 (context)
  - [Shared-memory occupancy limits](sm80/cuda/runtime/occupancy_shared.cu) - [Floating-point addition order](sm80/combination/numeric/fp_order.cu)
## 附录 A

- **PDF 523-531** - IEEE 数值表示, FP32/FP64 spacing, 特殊值 (lesson)
  - [Float integer bit interpretation](sm80/cuda/numeric/bitcast.cu) - [Floating-point special values](sm80/cuda/numeric/ieee_special.cu) - [Double precision and FP32 spacing](sm80/cuda/numeric/double_precision.cu) - [half conversion](sm80/cuda/numeric/half_conversion.cu) - [Explicit addition rounding](sm80/cuda/numeric/rounding_modes.cu) - [Fused versus separately rounded operations](sm80/combination/numeric/fma_rounding.cu)
- **PDF 532-534** - 舍入误差, ULP, 运算顺序与 FMA (lesson)
  - [Explicit addition rounding](sm80/cuda/numeric/rounding_modes.cu) - [Fused versus separately rounded operations](sm80/combination/numeric/fma_rounding.cu) - [Floating-point addition order](sm80/combination/numeric/fp_order.cu)
- **PDF 535-540** - 线性系统, 消元, pivoting 与数值稳定性 (lesson)
  - [Shared Gaussian elimination with partial pivoting](sm80/combination/numeric/gaussian_pivot.cu) - [Shared-memory reduction tree](sm80/combination/reduction/block_reduction.cu)
## 索引

- **PDF 541-555** - 术语索引, 用于回查正文与课程 (context)
