/* demo-meta
{
  "id": "sm90.ptx.tma.tma_load",
  "title": "Tensor map load",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "tma",
  "target": "sm_90",
  "learned": false,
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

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

// mbarrier.init.shared.b64 初始化一个 8 字节对齐的 shared barrier, 设置每 phase 的 arrival count.
// "r" 为 32 位 shared 地址, "n" 为立即数 count.
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
// 普通线程 shared 写入使用 generic proxy, TMA 使用 async proxy, 此 fence 将本线程的初始化发布给 async proxy.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// mbarrier.try_wait.parity 检查给定 parity 的 phase 完成状态, 可短暂挂起调用线程; selp 将谓词转换为 0/1.
// "=r" 为 32 位结果, "r" 为 shared 地址, 此处 phase 固定为 0.
#define MBARRIER_TRY_WAIT_PARITY(done, addr)                              \
    asm volatile(                                                         \
        "{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0;" \
        " selp.u32 %0, 1, 0, p; }"                                        \
        : "=r"(done)                                                      \
        : "r"(addr)                                                       \
        : "memory")
// mbarrier.arrive.expect_tx 将 pending arrival 减 1, 同时将预期事务字节数加入 tx-count.
// phase 完成须 arrival count 和 tx-count 同时归零; _ 表示丢弃 state token.
#define MBARRIER_ARRIVE_EXPECT_TX(bar, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "n"(bytes) : "memory")
// cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [dst],[tensorMap,{x,y}],[bar]:
// TMA 根据 2D 描述符计算 global 源地址, 将 box 指定的 tile 异步搬入 shared, 完成时减少 mbarrier 的事务字节数.
// %0=dst ("r", 32 位 shared 地址), %1=map ("l", 64 位描述符地址), %2/%3=x/y ("r", 32 位元素坐标), %4=bar ("r").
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
    // box={16,4} 表示一次搬运整块 4x16 tile, steps={1,1} 表示逐元素访问. 本例使用无 swizzle 布局.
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
        unsigned bar = init_barrier(&barrier);
        int ld_gmem_A_r = 0;
        int ld_gmem_A_c = 0;
        int st_smem_A_r = 0;
        int st_smem_A_c = 0;
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(s + st_smem_A_r * 16 + st_smem_A_c));
        // T0 提交整个 4x16 的 tile, 起始坐标 (x,y)=(列,行)=(0,0), 源布局由 descriptor 指定.
        // 逻辑矩阵的首行 [1,4,7,...,46], 第二行 [49,52,...,94], 共 64 个 int=256 B.
        // barrier init 后 (arrival,tx)=(1,0), expect_tx 后为 (0,256), TMA 完成后 (0,0) 并自动切换 phase.
        MBARRIER_ARRIVE_EXPECT_TX(bar, 256);
        TMA_LOAD_2D(addr, &map, ld_gmem_A_c, ld_gmem_A_r, bar);
        wait_barrier(bar);
    }
    // T0 等待成功才退出 if, __syncthreads 使其余 lane 一起等待拷贝完成, 然后读取整个 shared tile.
    __syncthreads();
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
