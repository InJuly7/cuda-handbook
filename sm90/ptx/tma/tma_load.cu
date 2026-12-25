/* demo-meta
{
  "id": "sm90.ptx.tma.tma_load",
  "title": "Tensor map load",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "tma",
  "target": "sm_90",
  "learned": true,
  "primitives": [
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
  ],
  "variants": [],
  "knowledge_points": [
    "TMA copies a two-dimensional global tile into shared memory; mbarrier tracks a 256-byte transaction."
  ],
  "prerequisites": [
    "sm90.cuda.tma.tensor_map",
    "sm90.ptx.async.bulk_load"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ],
  "driver_api": true
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda.h>

// CUDA_CHECK(call): 检查 CUDA Runtime API 调用结果.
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

// CUDA_DRIVER_CHECK(call): 检查 CUDA Driver API 调用结果.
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
// 在 addr 处开始第 0 轮, 将预期到达次数和剩余到达次数都设为 count, 事务计数清零.
// addr  (%0, "r"): CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// count (%1, "n"): 每轮预期到达次数, 编译期整数常量. 只有 T0 到达, 因此 count=1.
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
// fence.proxy.async.shared::cta: 发布线程对共享内存的写入.
// 使当前线程通过 generic proxy 完成的屏障的初始化对后续通过 async proxy 访问该区域的指令可见.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// mbarrier.try_wait.parity.shared.b64 p, [addr], 0: 查询第 0 轮是否完成.
// T0 用固定的 parity=0 检查 addr 处的屏障, 指令可短暂挂起线程. selp.u32 将谓词 p 转换为 done = p ? 1 : 0.
// done (%0, "=r"): 32 位输出, 0 表示需要重试, 1 表示指定轮次已完成, T0 可以读取共享内存中的数据.
// addr (%1, "r"):  CTA 共享内存中待查询屏障的 32 位地址, 需 8 字节对齐.
#define MBARRIER_TRY_WAIT_PARITY(done, addr)                              \
    asm volatile(                                                         \
        "{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0;" \
        " selp.u32 %0, 1, 0, p; }"                                        \
        : "=r"(done)                                                      \
        : "r"(addr)                                                       \
        : "memory")
// mbarrier.arrive.expect_tx.shared::cta.b64 _, [bar], bytes: 到达屏障并登记预期字节数.
// 将 bar 的剩余到达次数减 1, 同时将事务计数加上 bytes. 两者都归零后屏障才进入下一轮. _ 表示丢弃状态 token.
// bar   (%0, "r"): CTA 共享内存中接收 TMA 完成通知的屏障的 32 位地址, 需 8 字节对齐.
// bytes (%1, "n"): 登记的字节数, 编译期整数常量. 传入 256, 对应 64 个 int.
#define MBARRIER_ARRIVE_EXPECT_TX(bar, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "n"(bytes) : "memory")
// cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [dst], [map, {x, y}], [bar]: 异步加载二维 tile.
// 按 map 从全局内存的 (x,y) 起读取一个 tile 并写入共享内存 dst, 完成后从 bar 的事务计数中扣除拷贝的字节数.
// dst (%0, "r"): 目标 tile 的 32 位共享内存起始地址, 按 128 字节对齐.
// map (%1, "l"): 64 位张量描述符地址, 指向 64 字节对齐的只读 CUtensorMap, 包含全局内存基址, 步长和拷贝范围.
// x   (%2, "r"): 起始元素的 32 位有符号列坐标, 单位为元素, 传入 0.
// y   (%3, "r"): 起始元素的 32 位有符号行坐标, 单位为元素, 传入 0.
// bar (%4, "r"): 接收完成通知的 32 位共享内存屏障地址, 需 8 字节对齐.
#define TMA_LOAD_2D(dst, map, x, y, bar)                                               \
    asm volatile(                                                                      \
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes " \
        "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst),                                      \
        "l"(map),                                                                      \
        "r"(x),                                                                        \
        "r"(y),                                                                        \
        "r"(bar)                                                                       \
        : "memory")

void make_map(CUtensorMap* map, int* base) {
    // 4 行 16 列 int32 矩阵, 描述符维度以最快变化维度为首: dims={16列,4行}, stride[0]=64 B.
    // box={16,4} 表示一次搬运整块 4x16 tile, steps={1,1} 表示逐元素访问. 数据按无 swizzle 布局存放.
    uint64_t dims[2] = {16, 4}, stride[1] = {64};
    uint32_t box[2] = {16, 4}, steps[2] = {1, 1};
    CUDA_DRIVER_CHECK(cuTensorMapEncodeTiled(map,
                                             CU_TENSOR_MAP_DATA_TYPE_INT32,
                                             2,
                                             base,
                                             dims,
                                             stride,
                                             box,
                                             steps,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_NONE,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

__device__ unsigned init_barrier(unsigned long long* barrier) {
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(barrier));
    MBARRIER_INIT(address, 1);
    FENCE_PROXY_ASYNC_SHARED();
    return address;
}
__device__ void wait_barrier(unsigned address) {
    unsigned done;
    do {
        MBARRIER_TRY_WAIT_PARITY(done, address);
    } while (!done);
}

// const __grid_constant__ 使按值传入的 map 保持为 grid 共享的只读参数地址, 避免获取 &map 时产生线程私有副本.
__global__ void tma_load_kernel(const __grid_constant__ CUtensorMap map, int* output) {
    __shared__ __align__(128) int s[64];
    __shared__ __align__(8) unsigned long long barrier;
    if (threadIdx.x == 0) {
        // 只有线程 0 (T0) 到达 barrier, 所以初始化计数为 1. bar 指向共享内存中的 barrier.
        // &map 指向只读描述符, 其中的起始地址指向全局内存中的 input. addr 指向的 s[0].
        // 传入 (0,0) 选中 input[0], 描述符中的 box 决定搬多少. 这里 16*4*4=256 B.
        unsigned bar = init_barrier(&barrier);
        int ld_gmem_A_r = 0;
        int ld_gmem_A_c = 0;
        int st_smem_A_r = 0;
        int st_smem_A_c = 0;
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(s + st_smem_A_r * 16 + st_smem_A_c));
        // T0 提交整个 4x16 的 tile, 起始坐标 (x,y)=(列,行)=(0,0), 源布局由 descriptor 指定.
        // 逻辑矩阵的首行元素值 [1,4,7,...,46], 第二行 [49,52,...,94], 共 64 个 int=256 B.
        // T0 的操作和屏障状态. 最后一列记录换轮后的状态, TMA 可能在第一次查询前就完成.
        // Time ->      | init + fence | arrive.expect_tx | TMA issue   | TMA complete
        // -------------+--------------+------------------+-------------+--------------
        // phase        | 0            | 0                | 0           | 0 -> 1
        // pending      | 1            | 1 -> 0           | 0           | 0 -> 1
        // tx-count (B) | 0            | 0 -> 256         | 256         | 256 -> 0
        // s[37]        | unwritten    | unwritten        | in flight   | 112
        MBARRIER_ARRIVE_EXPECT_TX(bar, 256);
        // shared::cluster.global.mbarrier::complete_tx::bytes 必须用 bar 指向的 mbarrier 跟踪加载完成.
        // TMA 按完成的字节数扣减该屏障的 tx-count, bulk.wait_group 无法等待这次加载.
        TMA_LOAD_2D(addr, &map, ld_gmem_A_c, ld_gmem_A_r, bar);
        wait_barrier(bar);
    }
    // T0 等待成功才退出 if, __syncthreads 使其余 lane 一起等待拷贝完成, 然后读取整个 shared tile.
    __syncthreads();
    // 同一 warp 的 32 个线程都到达同步点后, 每人读两项. T5 读 i=5 和 i=37.
    // 第 0 行第 5 列 s[5]=16, 第 2 行第 5 列 s[37]=112, 分别写回 output[5] 和 output[37].
    for (int i = threadIdx.x; i < 64; i += 32) {
        int ld_smem_A_r = i / 16;
        int ld_smem_A_c = i % 16;
        int st_gmem_O_r = ld_smem_A_r;
        int st_gmem_O_c = ld_smem_A_c;
        output[st_gmem_O_r * 16 + st_gmem_O_c] = s[ld_smem_A_r * 16 + ld_smem_A_c];
    }
}

int main() {
    int source[64], result[64]{};
    for (int i = 0; i < 64; ++i) source[i] = i * 3 + 1;
    int *input = nullptr, *output = nullptr;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    alignas(64) CUtensorMap map{};
    make_map(&map, input);
    tma_load_kernel<<<1, 32>>>(map, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, source);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
