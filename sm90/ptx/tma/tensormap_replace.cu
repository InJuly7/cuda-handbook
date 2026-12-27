/* demo-meta
{
  "id": "sm90.ptx.tma.tensormap_replace",
  "title": "Device-side tensor map update",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "tma",
  "target": "sm_90a",
  "learned": true,
  "primitives": [
    "tensormap.replace.tile.global_address",
    "tensormap.replace.tile.global_dim",
    "tensormap.cp_fenceproxy",
    "fence.proxy.tensormap::generic.acquire",
    "tensormap.replace.tile.global_stride"
  ],
  "variants": [],
  "knowledge_points": [
    "Shared descriptor address, dimension and row byte stride are replaced, then published using a proxy fence and used by TMA with out-of-bounds zero fill."
  ],
  "prerequisites": [
    "sm90.ptx.tma.tma_load"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
  ],
  "driver_api": true
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cstdint>

// CUDA_CHECK(call): 检查 CUDA Runtime API 的调用结果.
// 执行 call 一次, 若返回值不是 cudaSuccess, 则打印文件名, 行号和错误信息并退出程序.
// call: 返回 cudaError_t 的 CUDA Runtime API 调用表达式.
#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// CUDA_DRIVER_CHECK(call): 检查 CUDA Driver API 的调用结果.
// 执行 call 一次, 若返回值不是 CUDA_SUCCESS, 则打印文件名, 行号和错误名并退出程序.
// call: 返回 CUresult 的 CUDA Driver API 调用表达式.
#define CUDA_DRIVER_CHECK(call)                                                                                    \
    do {                                                                                                           \
        CUresult err = (call);                                                                                     \
        if (err != CUDA_SUCCESS) {                                                                                 \
            const char* name = nullptr;                                                                            \
            cuGetErrorName(err, &name);                                                                            \
            std::fprintf(stderr, "CUDA driver error at %s:%d: %s\n", __FILE__, __LINE__, name ? name : "unknown"); \
            std::exit(EXIT_FAILURE);                                                                               \
        }                                                                                                          \
    } while (0)
// mbarrier.init.shared.b64 [addr], count: 初始化共享内存中的屏障.
// 在 addr 处开始第 0 轮, 将预期和剩余到达次数都设为 count, 事务计数清零.
// addr (%0, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// count (%1, "n"): 每轮预期到达次数, 编译期整数常量.
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
// mbarrier.arrive.expect_tx.shared::cta.b64 _, [addr], bytes: 在调用线程所在 CTA 的屏障上登记到达和预期传输量.
// 将 addr 处屏障的剩余到达次数减 1, 同时给 tx-count 加上 bytes. 两项都归零后屏障才进入下一轮. _ 丢弃状态令牌.
// addr (%0, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// bytes (%1, "r"): 32 位整数寄存器, 新增的预期字节数.
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes) : "memory")
// mbarrier.try_wait.parity.shared.b64 p, [addr], phase: 尝试等待目标轮次完成.
// 检查 addr 处由 phase 指定的轮次是否完成, 指令可短暂挂起调用线程. selp.u32 将谓词 p 转为 done = p ? 1 : 0.
// done (%0, "=r"): 32 位输出, 0 表示尚未确认完成, 需重试. 1 表示指定轮次已完成.
// addr (%1, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// phase (%2, "r"): 32 位输入, 取目标轮次的最低位 (0 或 1), 只查询当前轮或刚完成的上一轮.
#define MBARRIER_WAIT(done, addr, phase)                                                               \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" \
                 : "=r"(done)                                                                          \
                 : "r"(addr), "r"(phase)                                                               \
                 : "memory")
// fence.proxy.async.shared::cta: 发布调用线程对共享内存的写入.
// 使当前线程通过 generic proxy 完成的 CTA 共享内存写入对后续 async proxy 访问可见.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// tensormap.replace.tile.global_address.shared::cta.b1024.b64 [shared], gmem: 替换张量的全局内存基址.
// 将 shared 所指描述符中的基址改为 gmem, 张量形状和步长保持不变.
// shared (%0, "l"): 共享内存中 128 B (1024 位) 张量描述符的 64 位地址, 按 128 字节对齐.
// gmem (%1, "l"):   新数据区的 64 位全局内存地址, 无交错布局要求 16 字节对齐.
#define TENSORMAP_ADDRESS(shared, gmem) \
    asm volatile("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%0],%1;" ::"l"(shared), "l"(gmem) : "memory")
// tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [shared], dim, value: 更新张量某一维的元素数.
// 将 shared 所指描述符的第 dim 维长度设为 value, 不改变搬运块的形状.
// shared (%0, "l"): 共享内存中 128 B 张量描述符的 64 位地址, 按 128 字节对齐.
// dim (%1, "n"):    从 0 开始的维度编号, 必须是编译期立即数.
// value (%2, "r"):  该维度的元素数, 32 位无符号整数.
#define TENSORMAP_DIM(shared, dim, value) \
    asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0],%1,%2;" ::"l"(shared), "n"(dim), "r"(value) : "memory")
// tensormap.replace.tile.global_stride.shared::cta.b1024.b64 [shared], dim, stride: 更新张量的字节步长.
// 将 shared 所指描述符的第 dim 个步长字段设为 stride, 决定对应维度的索引每增加 1 时地址增加的字节数.
// shared (%0, "l"): 共享内存中 128 B 张量描述符的 64 位地址, 按 128 字节对齐.
// dim (%1, "n"):    从 0 开始的步长字段编号立即数, 对应张量的第 dim + 1 维.
// stride (%2, "l"): 64 位无符号字节步长.
#define TENSORMAP_STRIDE(shared, dim, stride) \
    asm volatile("tensormap.replace.tile.global_stride.shared::cta.b1024.b64 [%0],%1,%2;" ::"l"(shared), "n"(dim), "l"(stride) : "memory")
// tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [gmem], [shared], 128: 发布修改后的张量描述符.
// 整个 warp 一致执行, 将 shared 中的 128 B 描述符复制到 gmem, 用 GPU 范围的 release 操作发布修改.
// gmem (%0, "l"):   全局内存中目标描述符的 64 位地址, 按 128 字节对齐.
// shared (%1, "l"): 共享内存中 128 B 张量描述符的 64 位地址, 按 128 字节对齐.
#define TENSORMAP_PUBLISH(gmem, shared)                                                                                                           \
    asm volatile("tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [%0],[%1],128;" ::"l"(gmem), "l"(shared) \
                 : "memory")
// fence.proxy.tensormap::generic.acquire.gpu [gmem], 128: 获取已发布的描述符更新.
// 对 gmem 开始的 128 B 执行 acquire, 与此前的 release 配对, 使后续 TMA 能读取新描述符. 该指令不等待数据搬运完成.
// gmem (%0, "l"): 全局内存中已发布描述符的 64 位地址, 按 128 字节对齐.
#define TENSORMAP_ACQUIRE(gmem) asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0],128;" ::"l"(gmem) : "memory")
// cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [dst], [map, {x, y}], [bar]: 异步加载二维张量块.
// 按 map 描述的布局从全局内存坐标 (x, y) 加载一个张量块到 dst, 完成后从 bar 的事务计数中扣除整个块的字节数.
// dst (%0, "r"): 目标共享内存的 32 位地址, 按 128 字节对齐.
// map (%1, "l"): 全局内存中已发布描述符的 64 位地址, 按 128 字节对齐.
// x (%2, "r"):   32 位有符号起始列坐标, 单位为元素.
// y (%3, "r"):   32 位有符号起始行坐标, 单位为元素.
// bar (%4, "r"): CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
#define TMA_LOAD(dst, map, x, y, bar)                                                                                              \
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];" ::"r"(dst), \
                 "l"(map),                                                                                                         \
                 "r"(x),                                                                                                           \
                 "r"(y),                                                                                                           \
                 "r"(bar)                                                                                                          \
                 : "memory")
__global__ void tensormap_replace_kernel(const __grid_constant__ CUtensorMap original, int* data, CUtensorMap* published, int* out) {
    __shared__ __align__(128) CUtensorMap desc;
    __shared__ __align__(128) int tile[64];
    __shared__ __align__(8) unsigned long long mbarrier;
    unsigned long long desc_addr = __cvta_generic_to_shared(&desc);
    unsigned mbarrier_addr = static_cast<unsigned>(__cvta_generic_to_shared(&mbarrier));
    if (threadIdx.x == 0) {
        // T0 将 Host 创建的 map (核函数参数 original) 复制到共享内存, 只修改副本 desc.
        desc = original;
        // T0 将 desc 中的全局内存基址 globalAddress 从 base 改为 data.
        TENSORMAP_ADDRESS(desc_addr, data);
        // T0 将有效行数 globalDim[1] 从 4 改为 2, 列数 globalDim[0] 仍为 16.
        TENSORMAP_DIM(desc_addr, 1, 2);
        // T0 将行距 globalStrides[0] 从 64 B 改为 128 B, 第 1 行的起点从 data[16] 移到 data[32].
        TENSORMAP_STRIDE(desc_addr, 0, 128ull);
        // 只有 T0 登记到达, 所以预期到达次数为 1. 初始化后使屏障对异步搬运可见.
        MBARRIER_INIT(mbarrier_addr, 1);
        FENCE_PROXY_ASYNC_SHARED();
    }
    __syncwarp();
    // __syncwarp() 后, T0~T31 共同将共享内存中的 desc 复制到全局内存 published 并发布更新.
    TENSORMAP_PUBLISH(published, desc_addr);
    // T0~T31 各自对 published 执行 acquire. 随后 T0 使用更新后的描述符发起 TMA 加载.
    TENSORMAP_ACQUIRE(published);
    if (threadIdx.x == 0) {
        // boxDim = {16, 4} 和 elementStrides = {1, 1} 保持不变,
        // T0 仍按 4 行 16 列登记 256 B.
        MBARRIER_EXPECT(mbarrier_addr, 256);
        int ld_gmem_A_r = 0;
        int ld_gmem_A_c = 0;
        int st_smem_A_r = 0;
        int st_smem_A_c = 0;
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(tile + st_smem_A_r * 16 + st_smem_A_c));
        // 从 (0, 0) 开始, 第 0, 1 行分别读取 data[0..15] 和 data[32..47], 得到 1..16 和 33..48.
        // TMA 根据 globalDim 判断越界, 按 globalStrides 计算有效行的地址, 由硬件对越界的第 2, 3 行填零.
        TMA_LOAD(addr, published, ld_gmem_A_c, ld_gmem_A_r, mbarrier_addr);
    }
    unsigned done;
    // 每个 lane 等待 phase0 完成, 确认 TMA 已将有效数据和越界零写入 shared 后再读回.
    do {
        MBARRIER_WAIT(done, mbarrier_addr, 0);
    } while (!done);
    for (int i = threadIdx.x; i < 64; i += 32) {
        int ld_smem_A_r = i / 16;
        int ld_smem_A_c = i % 16;
        int st_gmem_O_r = ld_smem_A_r;
        int st_gmem_O_c = ld_smem_A_c;
        out[st_gmem_O_r * 16 + st_gmem_O_c] = tile[ld_smem_A_r * 16 + ld_smem_A_c];
    }
}
int main() {
    int h[64], out[64]{};
    for (int i = 0; i < 64; ++i) h[i] = i + 1;
    int *base = nullptr, *data = nullptr, *result = nullptr;
    CUtensorMap* published = nullptr;
    CUDA_CHECK(cudaMalloc(&base, sizeof(h)));
    CUDA_CHECK(cudaMalloc(&data, sizeof(h)));
    CUDA_CHECK(cudaMalloc(&result, sizeof(out)));
    CUDA_CHECK(cudaMalloc(&published, sizeof(CUtensorMap)));
    CUDA_CHECK(cudaMemcpy(data, h, sizeof(h), cudaMemcpyHostToDevice));
    alignas(64) CUtensorMap map{};
    uint64_t dims[] = {16, 4}, strides[] = {64};
    uint32_t box[] = {16, 4}, steps[] = {1, 1};
    // 将二维 INT32 张量编码到 map (tensorMap = &map), globalAddress = base, 维度顺序为 (列, 行).
    // globalDim 传入 dims = {16, 4}, 表示 16 列 4 行. 相邻列间隔 4 B.
    // globalStrides 传入 strides = {64}, 表示相邻行间隔 64 B.
    // boxDim 传入 box = {16, 4}, 每次搬运 16 列 4 行.
    // elementStrides 传入 steps = {1, 1}, 沿列和行的采样步长均为 1.
    CUDA_DRIVER_CHECK(cuTensorMapEncodeTiled(&map,
                                             CU_TENSOR_MAP_DATA_TYPE_INT32,
                                             2,
                                             base,
                                             dims,
                                             strides,
                                             box,
                                             steps,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_NONE,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    tensormap_replace_kernel<<<1, 32>>>(map, data, published, result);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out, result, sizeof(out), cudaMemcpyDeviceToHost));
    verify::generated(out, [](int i) { return i < 16 ? i + 1 : (i < 32 ? i + 17 : 0); });
    CUDA_CHECK(cudaFree(published));
    CUDA_CHECK(cudaFree(base));
    CUDA_CHECK(cudaFree(data));
    CUDA_CHECK(cudaFree(result));
}
