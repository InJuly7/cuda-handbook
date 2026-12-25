/* demo-meta
{
  "id": "sm90.ptx.tma.tma_store",
  "title": "Tensor map store",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "tma",
  "target": "sm_90",
  "learned": true,
  "primitives": [
    "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group"
  ],
  "variants": [
    "cp.async.bulk.wait_group.read"
  ],
  "knowledge_points": [
    "TMA writes shared tiles to a two-dimensional global tensor; bulk group wait completes the store.",
    "Waiting on reads permits safe reuse of the source shared buffer; a full wait completes destination writes."
  ],
  "prerequisites": [
    "sm90.ptx.tma.tma_load",
    "sm90.ptx.async.bulk_store"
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

// fence.proxy.async.shared::cta: 发布线程对共享内存的写入.
// 使当前线程通过 generic proxy 完成的源 tile 的写入对后续通过 async proxy 访问该区域的指令可见.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [map, {x, y}], [src]: 异步写回二维 tile.
// 从共享内存 src 读取整个 tile, 按 map 写入全局内存中以 (x,y) 为起点的区域, 由发起线程用 bulk group 跟踪进度.
// map (%0, "l"): 64 位张量描述符地址, 指向 64 字节对齐的只读 CUtensorMap, 包含全局内存基址, 步长和拷贝范围.
// x   (%1, "r"): 起始元素的 32 位有符号列坐标, 单位为元素, 传入 0.
// y   (%2, "r"): 起始元素的 32 位有符号行坐标, 单位为元素, 传入 0.
// src (%3, "r"): 源 tile 的 32 位共享内存起始地址, 按 128 字节对齐.
#define TMA_STORE_2D(map, x, y, src) \
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" ::"l"(map), "r"(x), "r"(y), "r"(src) : "memory")
// cp.async.bulk.commit_group: 提交一个异步拷贝组.
// 将当前线程此前尚未分组的 bulk_group 操作归入新组, 供该线程随后按组等待.
#define CP_ASYNC_BULK_COMMIT_GROUP() asm volatile("cp.async.bulk.commit_group;" ::: "memory")
// cp.async.bulk.wait_group.read n: 等待异步组读完源数据.
// 当前线程等待除最近 n 组外的所有已提交组读完共享内存源数据. 这些组读过的源区域可复用, 前提是没有其他访问者. 全局写入仍可能进行中.
// n (%0, "n"): 允许仍未读完的最新组数上限, 非负整数立即数.
#define CP_ASYNC_BULK_WAIT_GROUP_READ(n) asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(n) : "memory")
// cp.async.bulk.wait_group n: 等待异步组完成写回.
// 当前线程等待除最近 n 组外的所有已提交组完成全部操作. n=0 时连最近一组对全局内存的写入也已完成.
// n (%0, "n"): 允许仍未完成的最新组数上限, 非负整数立即数.
#define CP_ASYNC_BULK_WAIT_GROUP(n) asm volatile("cp.async.bulk.wait_group %0;" ::"n"(n) : "memory")

void make_map(CUtensorMap* map, int* base) {
    // dims={16列,4行}, stride[0]=64 B, box={16,4} 指定整个 4x16 tile, steps={1,1} 逐元素访问, 无 swizzle.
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

__global__ void tma_store_kernel(const __grid_constant__ CUtensorMap map, const int* input) {
    __shared__ __align__(128) int s[64];
    // 例如 T5 先写第 0 行第 5 列 s[5]=16, 再写第 2 行第 5 列 s[37]=112.
    // 两次相隔 32 个 int, 即 2 行. 同一 warp 的 32 个线程合起来填满 4 行.
    for (int i = threadIdx.x; i < 64; i += 32) {
        int ld_gmem_A_r = i / 16;
        int ld_gmem_A_c = i % 16;
        int st_smem_A_r = ld_gmem_A_r;
        int st_smem_A_c = ld_gmem_A_c;
        s[st_smem_A_r * 16 + st_smem_A_c] = input[ld_gmem_A_r * 16 + ld_gmem_A_c];
    }
    // 32 个 lane 各填入 2 个 int 到 shared, 例如 T0 写 s[0]=1,s[32]=97, 共 64 个 int.
    // 每个线程执行自己的 proxy fence 后再 CTA 同步, T0 才能通过 async proxy 读取完整 tile.
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    if (threadIdx.x == 0) {
        int ld_smem_A_r = 0;
        int ld_smem_A_c = 0;
        int st_gmem_O_r = 0;
        int st_gmem_O_c = 0;
        // addr 指向共享内存中的 s[0]. &map 指向只读描述符, 其中记录了全局内存中 output 的首地址.
        // 例如 s[37] 对应 (x,y)=(5,2), 目标字节偏移为 2*64+5*4=148 B, 即 output[37].
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(s + ld_smem_A_r * 16 + ld_smem_A_c));
        // T0 一次写回 4x16 int32 (256 B), global 目标坐标为 (列,行)=(0,0), 源为 s[0..63].
        // global.shared::cta.bulk_group 没有 mbarrier 操作数, 无法用 mbarrier 跟踪这次写回的完成状态.
        // T0 用 commit_group 提交这次写回, 再用 wait_group 等待写回完成.
        TMA_STORE_2D(&map, st_gmem_O_c, st_gmem_O_r, addr);
        CP_ASYNC_BULK_COMMIT_GROUP();
        // READ(0) 返回时已读完 shared 源, 可以覆盖 shared; global 写入此时仍可能未完成.
        // 两个 wait 都只有 T0 执行, 0 表示要等完 T0 已提交的所有组. 若其他线程要复用 s, 还需与 T0 同步.
        CP_ASYNC_BULK_WAIT_GROUP_READ(0);
        // WAIT(0) 等待全部 global 写入完成, kernel 结束后由 host 同步及回传验证整块结果.
        CP_ASYNC_BULK_WAIT_GROUP(0);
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
    make_map(&map, output);
    tma_store_kernel<<<1, 32>>>(map, input);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, source);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
