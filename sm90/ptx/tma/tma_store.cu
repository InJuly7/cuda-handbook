/* demo-meta
{
  "id": "sm90.ptx.tma.tma_store",
  "title": "Tensor map store",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "tma",
  "target": "sm_90",
  "learned": false,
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

// 普通 shared 写入使用 generic proxy, TMA store 从 async proxy 读取数据, 此 fence 发布本线程的 shared 写入.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [tensorMap,{x,y}],[src]: 根据 2D 描述符计算 global 目的地址.
// 一次将 box 指定的完整 tile 从 shared 异步写入 global, 以 bulk_group 跟踪完成.
// %0=map ("l", 64 位描述符地址), %1/%2=x/y ("r", 32 位元素坐标), %3=src ("r", 32 位 shared 地址).
#define TMA_STORE_2D(map, x, y, src) \
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" ::"l"(map), "r"(x), "r"(y), "r"(src) : "memory")
// commit_group 把本线程此前未提交的 bulk 操作划为一个组, 后续 wait 指定要保留的未完成组数.
#define CP_ASYNC_BULK_COMMIT_GROUP() asm volatile("cp.async.bulk.commit_group;" ::: "memory")
// wait_group.read N 等待除最近 N 个组外的旧组读完 shared 源, 此后可安全复用源 buffer.
// wait_group N 等待旧 group 整个异步操作完成 (包括写入 global); "n" 指定编译期立即数 N.
#define CP_ASYNC_BULK_WAIT_GROUP_READ(n) asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(n) : "memory")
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
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(s + ld_smem_A_r * 16 + ld_smem_A_c));
        // T0 一次写回 4x16 int32 (256 B), global 目标坐标为 (列,行)=(0,0), 源为 s[0..63].
        TMA_STORE_2D(&map, st_gmem_O_c, st_gmem_O_r, addr);
        CP_ASYNC_BULK_COMMIT_GROUP();
        // READ(0) 返回时已读完 shared 源, 可以覆盖 shared; global 写入此时仍可能未完成.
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
