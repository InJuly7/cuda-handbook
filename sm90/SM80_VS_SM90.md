# SM80 到 SM90: 42 个 Hopper demo 对照

按 [学习清单](../LEARNING_TEMP.md) 的第 286 到 327 课分主题排列. 点击编号打开源码. [看 SMem -> GMem 的完整 PTX](#bulk-store) / [看 packed FP8 的字节布局](#fp8)

| 能力边界 | 在课程里怎么区分 |
|---|---|
| SM80 已有 | 309 的 `test_wait.parity` 可以立即查询. 286 的 `try_wait.parity` 到 SM90 才支持. |
| SM89 已支持 | 289 到 291 和 302 练习 FP8 编码和打包. Ada 已有 FP8 硬件支持. |
| SM90 新增 | 293/294 双向 bulk, 295 到 297 多维 TMA, 292 跨 CTA 访问共享内存, 287/288 矩阵写回. |
| 本课指定 `sm_90a` | 6 个 WGMMA, 300 动态寄存器预算和 315 设备端修改描述符. 表中逐项标出, 其余 34 项编译目标为 `sm_90`. |
| 软件与组合 | 301 演示驱动接口查询. 304 到 308, 318, 319, 326 演示 FP8 算法, 可分别观察数据格式和缩放策略. |

GMem = 全局内存, SMem = 共享内存, Reg = 寄存器, CTA = 一个线程块. PTX 中先写目标, 再写源. 例如 `.global.shared::cta` 表示 SMem -> GMem.

| 想看什么 | 对应实验 |
|---|---|
| SM80 的 `cp.async` 只能单向拷贝, SM90 如何反向写回? | [293 读入](ptx/async/bulk_load.cu) 和 [294 写回](ptx/async/bulk_store.cu), 再对照 [297 二维写回](ptx/tma/tma_store.cu) |
| 如何从 32 个线程的矩阵乘法过渡到 128 个线程? | [298 FP16 SS](ptx/matrix/wgmma_ss.cu) 和 [316 FP8 SS](ptx/matrix/wgmma_fp8_ss.cu) |
| 如何从单个线程块扩展到多个线程块? | [292 跨块寻址](cuda/cluster/cluster_group.cu), [310 远端到达](ptx/synchronization/cluster_barrier_remote.cu), [311 远端写入](ptx/synchronization/cluster_barrier_tx.cu) |

## 1. 异步搬运与流水线

| 编号 / demo | SM80 怎么做 | 本课看什么 |
|---|---|---|
| [293 Bulk load](ptx/async/bulk_load.cu) | [cp.async.ca](../sm80/ptx/async/cp_async.cu) 每线程搬 4/8/16 B, GMem -> SMem. | T0 一次发起 128 B. `mbarrier.arrive.expect_tx` 登记 128 B 并到达一次, 拷贝完成时扣掉 128 B. 到达计数和事务计数都归零才能换轮. |
| [294 Bulk store](ptx/async/bulk_store.cu) | SMem -> Reg -> GMem, 线程先 `ld.shared` 再 `st.global`. | **新增反向异步拷贝**. T0 一次发起 SMem -> GMem 的 128 B 写回, 数据无需经过线程寄存器. 用 bulk group 等待写回. |
| [312 全局内存 proxy fence](ptx/async/fence_proxy_global.cu) | 普通写入和普通读取用 generic proxy, 同一 warp 可用 `__syncwarp()` 协调. | 各 lane 先写 GMem, 再用 `fence.proxy.async.global` 发布写入, 最后同步 warp. T0 才通过 async proxy 读 GMem. 与 294 对比源地址空间. |
| [314 双槽环形缓冲](combination/async/mbarrier_ring.cu) | 双缓冲可用 `cp.async` 组跟踪各线程的搬运. | **组合**. 两个槽各有自己的 mbarrier, 依次访问槽 0,1,0,1, 等待的 parity 依次为 0,0,1,1. 观察什么时候允许覆盖旧数据. |
| [327 生产者与消费者](combination/async/warp_specialized_pipeline.cu) | SM80 也能分工, 普通 `cp.async` 由发起线程跟踪完成. | **组合**. 生产者 warp 的一个线程发起 bulk, 四个消费者 warp 等 ready, 消费完用另一道屏障归还槽位. |

<a id="bulk-store"></a>

### 294. 为什么 bulk store 多了一个 fence?

[294 的核函数](ptx/async/bulk_store.cu#L66) 中, 32 个线程各写一个 int. 下面保留 PTX 的完整指令和操作数, 用符号名代替 inline asm 占位符. 第一段由每个写入者执行, 第二段只由 T0 执行.

```ptx
// 每个线程普通写入 s[lane] 后, 让 async proxy 能看到自己的写入.
fence.proxy.async.shared::cta;
bar.sync 0;  // 示意源码中的 __syncthreads(), 全 CTA 会合.
```

```ptx
// 只有 T0 执行. output 是 64 位全局地址, addr 是 32 位共享地址, 两者都按 16 B 对齐.
cp.async.bulk.global.shared::cta.bulk_group [output], [addr], 128;
cp.async.bulk.commit_group;
cp.async.bulk.wait_group 0;
```

**拷贝前看谁来读, 拷贝后看谁来等.** 普通写入走 generic proxy, bulk 读取走 async proxy. 每个线程的 fence 建立跨访问方式的顺序, CTA 同步让 T0 等齐写入者. T0 最后等自己提交的组全部完成, 此时 T5 写的 `s[5]=16` 已到达 `output[5]`.

反过来看 293, `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [dest], [input], 128, [bar];` 用共享内存里的屏障通知完成. SM80 的 `cp.async.ca.shared.global` 也能异步执行, 但走 generic proxy, 只能从 GMem 搬到 SMem.


## 2. Tensor Map 与 TMA

| 编号 / demo | SM80 怎么做 | 本课看什么 |
|---|---|---|
| [295 创建 Tensor Map](cuda/tma/tensor_map.cu) | 线程根据行列坐标和行跨度计算地址. | Host 用 `cuTensorMapEncodeTiled` 把基址, 维度, 步长和 tile 形状编码进描述符. 本例 16 列 x 4 行, 数据共 256 B, 描述符占 128 B. 这一步只描述布局. |
| [296 TMA load](ptx/tma/tma_load.cu) | 逐行计算源地址, 分发多条 `cp.async`. | 用 `cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes` 传入描述符和二维坐标, TMA 计算地址并搬入 tile, 完成时通知屏障. |
| [297 TMA store](ptx/tma/tma_store.cu) | 各线程分担全局地址计算和写回. | 用 `cp.async.bulk.tensor.2d.global.shared::cta.bulk_group` 写回 tile. `wait_group.read 0` 后可复用源, `wait_group 0` 等目标写完. |
| [315 设备端修改描述符](ptx/tma/tensormap_replace.cu) **sm_90a** | 没有 TMA 描述符, 可直接在 kernel 中调整指针和索引. | 在 SMem 修改 Tensor Map 的基址, 行数从 4 改到 2, 行跨度从 64 B 改到 128 B, 发布后用新描述符发起 TMA. 对照 295 的 Host 编码. |

294 与 297 都是 SMem -> GMem. **连续的一段数据**看 294 的地址和字节数, **带行跨度的二维块**看 297 的 Tensor Map 和坐标.

## 3. mbarrier 与跨线程块协作

| 编号 / demo | SM80 怎么做 | 本课看什么 |
|---|---|---|
| [286 按奇偶轮等待](ptx/synchronization/mbarrier_parity.cu) | [mbarrier.arrive](../sm80/ptx/synchronization/mbarrier_arrive.cu) 返回 token, 可用 `test_wait` 查询. | 新增 `mbarrier.try_wait.parity`, 可短暂挂起再返回. 用 0 和 1 交替跟踪轮次, 返回 false 仍需重试. |
| [309 立即查询奇偶轮](ptx/synchronization/mbarrier_test_parity.cu) | **已有**. SM80 可用 `mbarrier.test_wait.parity` 查询本轮是否完成. | 对比 286. 本例在到达前后各查一次 parity=0, 观察结果从 0 变 1. 省去保存 token, 调用者要跟踪轮次. |
| [292 Cluster 与 DSM](cuda/cluster/cluster_group.cu) | 每个 CTA 直接访问自己的 SMem, 跨 CTA 常经 GMem 交换. | 同一 cluster 的 CTA 可用 `map_shared_rank` 访问彼此的 SMem. 用 `cluster.sync()` 协调初始化和退出. |
| [310 远端到达](ptx/synchronization/cluster_barrier_remote.cu) | CTA 内线程向本地 mbarrier 报到. | 用 `mapa.shared::cluster` 定位对方的屏障, 两个 CTA 各向对方 arrive, 再等待本地屏障. |
| [311 远端异步写入](ptx/synchronization/cluster_barrier_tx.cu) | 本地屏障可跟踪到达和 cp.async 完成, 跨 CTA 传值通常另走 GMem. | 向对端 arrive 一次并登记 4 B, `st.async.shared::cluster.mbarrier::complete_tx::bytes.u32` 写入一个值, 数据到达后扣掉 4 B. |
| [321 分布式直方图](combination/histogram/cluster_histogram.cu) | 各 CTA 生成局部桶, 再经全局原子加或第二个 kernel 合并. | **组合**. 两个 CTA 通过 DSM 读取对方的桶, 退出前完成合并. 对照 292 看远端 SMem 的生命周期. |
| [323 运行时指定 cluster](cuda/runtime/cluster_launch_attribute.cu) | 启动时设置 grid 和 block 维度. | 用 `cudaLaunchAttributeClusterDimension` 在启动时指定哪些 block 组成一个 cluster, 再观察 rank. |

<a id="fp8"></a>

## 4. FP8 格式与打包

**FP8 是每个数怎么编码, packed FP8 是多个编码怎么排进一个存储单元.** E4M3 用 4 位指数和 3 位尾数, E5M2 用 5 位指数和 2 位尾数, 各有 1 位符号. E4M3 在相同指数下保留更多有效位, E5M2 覆盖更大的数值范围.

SM80 有 [half2](../sm80/cuda/numeric/half2_conversion.cu) 等打包方式. Ada SM89 已支持 FP8 Tensor Core 和成对 FP8 转换, 例如 `cvt.rn.satfinite.e4m3x2.f32 d, a, b;`. CUDA 类型能否使用, PTX 能否直接转换, 以及能否执行 Hopper WGMMA 是三个问题. 下表中的 CUDA API 不保证编译成某一条固定指令.

### 4.1 从单个编码到 packed FP8

查找 `pack_fp8` 时可直接看 291 的 x2 转换和 302 的 x4 类型. 以 291 为例, 一次转换两个数, 后续按字节拆开即可验证顺序.

```text
float2          x = 1.0          y = 2.0
E4M3            0x38             0x40
packed x2       bits[7:0]        bits[15:8]
uint16          (0x40 << 8) + 0x38 = 0x4038
```

| 编号 / demo | SM80 怎么做 | 本课看什么 |
|---|---|---|
| [289 FP8 标量](cuda/numeric/fp8_conversion.cu) | 常用 FP16/BF16 存一个值, 每项 2 B. | **SM89 已有 FP8 支持**. 用 `__nv_fp8_e4m3` 和 `__nv_fp8_e5m2` 做往返转换, 每项 1 B, 比较格式. |
| [290 原始编码](cuda/numeric/fp8_raw_conversion.cu) | 可查看 FP16 的 16 位位模式. | 用 `__nv_cvt_float_to_fp8` 指定饱和方式和格式. E4M3 的 1.0 编成 `0x38`, 再用 `__nv_cvt_fp8_to_halfraw` 解码. |
| [291 Packed FP8 x2](cuda/numeric/fp8x2_conversion.cu) | 一个 `half2` 占 32 位. | 用 `__nv_cvt_float2_to_fp8x2` 把两个值装入 16 位. 输入 (1,2), 低字节 0x38, 高字节 0x40, 合起来是 `0x4038`. |
| [302 Packed FP8 x4](cuda/numeric/fp8x4_conversion.cu) | 32 位能装两个 FP16, 也能用移位手工拼四个字节. | 用 `__nv_fp8x4_e4m3` 把四个分量装入 32 位, 再转回 float4 检查顺序. 这里的 x4 表示 4 个分量共占 4 B. |

### 4.2 FP8 组合实验: scale 放在哪里?

| 编号 / demo | SM80 怎么做 | 本课看什么 |
|---|---|---|
| [304 半 warp 分块量化](combination/numeric/fp8_block_quant.cu) | 归约绝对值最大值可用 shuffle. | 16 个 lane 共用一个反量化系数 `scale=amax/448`, 保存 `FP8(x/scale)`, 用乘法还原. scale 由软件计算. |
| [305 向量主体和尾部](combination/numeric/fp8_scale_tail.cu) | 向量化访存也要处理尾部越界. | 19 项拆为 4 组 x4 加 3 个标量, 检查第 20 个哨兵保持原值. |
| [306 融合 SiLU](combination/numeric/fused_silu_fp8.cu) | 已有 SiLU 和逐元素乘法. | 在寄存器中算 SiLU(gate) 乘 up, 缩放后直接转 FP8, 省去写回中间浮点结果. |
| [307 RMSNorm 双输出](combination/reduction/rmsnorm_multi_scale.cu) | 已有 FP32 归一化和归约. | 同一个归一化结果套用两套 scale, 得到两份 FP8 输出, 观察量化误差差异. |
| [308 KV cache 按 head 量化](combination/numeric/kv_fp8_per_head.cu) | 已有 warp 最大值归约. | 每个 head 单独保存一个 scale 和一组 FP8 值. 比较 304 的每 16 项共享一个 scale. |
| [318 Attention 的 Q/K/V 缩放](combination/matrix/attention_fp8_scales.cu) | 已有点积和稳定 softmax. | Q 和 K 按 token 反量化, 在 softmax 前校正分数. V 按 head 缩放, 在加权求和时使用. |
| [319 Attention 的概率缩放](combination/matrix/attention_fp8_probability.cu) | 概率直接参与 PV 累加. | 先将 P 乘 64 再转 E4M3, 与 V 相乘累加后除以 64. 观察缩放如何影响小概率的表示. |
| [326 GEMM 按张量缩放](combination/matrix/fp8_per_tensor_gemm.cu) | 已有 FP32 累加和 BF16 输出转换. | A 和 B 各用一个常数 scale, 将 0.5 x 0.25 合成 0.125 放在累加后应用. 对照 318 中随 token 变化的系数. |

这 8 个组合实验用 CUDA C++ 验证量化和缩放算法. 要看 FP8 Tensor Core 指令, 直接读 316 和 324.

## 5. 矩阵存储与 Warpgroup MMA

| 输入 | SS (共享内存 / 共享内存) | RS (寄存器 / 共享内存) |
|---|---|---|
| FP16 | [298 布局](figure/wgmma_ss.svg) | [299 布局](figure/wgmma_rs.svg) |
| FP8 | [316 布局](figure/wgmma_fp8_ss.svg) | [324 布局](figure/wgmma_fp8_rs.svg) |
| BF16 | [317 布局](figure/wgmma_bf16_ss.svg) | [325 布局](figure/wgmma_bf16_rs.svg) |

[共享内存 bank 冲突与 XOR 映射对比](figure/bank-mapping.png)

| 编号 / demo | SM80 怎么做 | 本课看什么 |
|---|---|---|
| [287 stmatrix](ptx/matrix/stmatrix.cu) | [ldmatrix](../sm80/ptx/matrix/ldmatrix.cu) 从 SMem 加载矩阵片段, 写回可用普通 store. | 新增 `stmatrix.sync.aligned.x1.m8n8.shared.b16`, 一个 warp 协作将寄存器片段写入 SMem. 对照 x1/x2/x4 的寄存器数. |
| [288 stmatrix 转置](ptx/matrix/stmatrix_trans.cu) | 可手工换算写入坐标. | 加 `.trans` 后在存储时交换行列, 对照 287 追踪同一个 lane 的低半字和高半字落点. |
| [298 FP16 SS](ptx/matrix/wgmma_ss.cu) **sm_90a** | [mma.sync](../sm80/ptx/matrix/mma_sync_f32.cu) 由 32 个线程提供寄存器片段. | 128 线程协作执行 `wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16`. A/B 都用 SMem 描述符, 等待组完成后读累加器. |
| [299 FP16 RS](ptx/matrix/wgmma_rs.cu) **sm_90a** | A/B 都由寄存器提供. | A 来自寄存器, B 来自 SMem 描述符. 与 298 同形状, 重点看 A 的寄存器布局. |
| [316 FP8 SS](ptx/matrix/wgmma_fp8_ss.cu) **sm_90a** | SM80 没有原生 FP8 MMA. | A/B 都是共享内存中的 E4M3, `m64n8k32.f32.e4m3.e4m3` 用 FP32 累加. 对比 298, K 从 16 变为 32. |
| [324 FP8 RS](ptx/matrix/wgmma_fp8_rs.cu) **sm_90a** | SM80 可打包字节, 缺少 FP8 WGMMA. | 每个 lane 用 4 个 32 位寄存器提供 16 个 FP8 A 元素, B 仍用共享内存描述符. |
| [317 BF16 SS](ptx/matrix/wgmma_bf16_ss.cu) **sm_90a** | 已有 BF16 Tensor Core 乘加. | 保留 BF16 输入和 FP32 累加, 改用 4 个 warp 异步计算 `m64n8k16`, A/B 都在 SMem. |
| [325 BF16 RS](ptx/matrix/wgmma_bf16_rs.cu) **sm_90a** | 已有寄存器片段形式的 BF16 MMA. | A 用 4 个寄存器提供 8 个 BF16, B 来自 SMem. 对比 324 看每个寄存器的元素数. |
| [300 寄存器预算](ptx/execution/setmaxnreg.cu) **sm_90a** | 用编译选项或 launch bounds 控制静态预算. | 用 `setmaxnreg.dec` 和 `setmaxnreg.inc` 在 CTA 内重新分配寄存器预算. 生产者降到每线程 32 个, 消费者升到 192 个. |

SS 和 RS 表示 A/B 的来源, S 代表 SMem, R 代表寄存器. `wgmma.commit_group` 和 `wgmma.wait_group` 跟踪矩阵计算, 与 294 的 bulk 拷贝组分别计数.

## 6. 启动控制, 归约与多 GPU

| 编号 / demo | SM80 怎么做 | 本课看什么 |
|---|---|---|
| [301 按版本查询入口](cuda/runtime/driver_entry_point.cu) | 动态查询 Driver API 属于软件接口, 可用于已有驱动功能. | 用 `cudaGetDriverEntryPointByVersion` 按 CUDA 12.0 版本号 12000 查询 `cuTensorMapEncodeTiled`. 本课关注查找 TMA 入口, 成功返回指针只说明驱动提供该接口. |
| [303 程序化依赖启动](cuda/runtime/programmatic_launch.cu) | 同一 stream 通常等前一个 kernel 完成后才启动下一个. | 主 kernel 用 `cudaTriggerProgrammaticLaunchCompletion` 允许后继提前启动. 后继可先做独立工作, 读依赖数据前调用 `cudaGridDependencySynchronize`. |
| [313 BF16 向量归约写回](ptx/memory/red_bf16_vector.cu) | 可先用 FP32 缓冲区逐项 atomicAdd, 最后转回 BF16. | 用 `red.global.add.noftz.v4.bf16x2` 一次对 4 对 BF16 做逐元素原子加, 共 8 项. 每个 BF16 元素分别保证原子性, 8 项可以分步生效. |
| [320 Warp 选举](ptx/warp/elect_sync.cu) | 用 `__ballot_sync` 和 `__ffs` 找到参与者中的第一个 lane. | 用 `elect.sync` 直接选出一个参与 lane. 验证只有一个线程当选, 可让它负责提交一次操作. |
| [322 NVLink 多播归约](ptx/memory/multimem_allreduce.cu) | 多 GPU 可先传输各自结果再合并. | 本例需要两块支持 multicast 的 GPU. `multimem.ld_reduce` 读取多份映射并归约, `multimem.st` 将结果写回各份映射. |

## 核对架构边界

[PTX 屏障说明](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-mbarrier-test-wait) 列出了 test_wait 和 try_wait 的不同目标要求. 309 的 kernel 使用 `test_wait`, 文件中另有 `try_wait` 宏供对照.

- [NVIDIA Hopper 调优指南](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) 介绍 TMA 双向搬运, cluster 和分布式共享内存.
- [NVIDIA Ada 调优指南](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html) 和 [PTX cvt](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt) 可核对 SM89 的 FP8 支持.
- [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) 中搜索 `Target ISA Notes` 核对具体指令和修饰符, 搜索 `Proxies` 对照普通访问与异步访问的顺序要求.
