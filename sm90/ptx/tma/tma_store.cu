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

// fence.proxy.async.shared::cta 建立 CTA shared 的 generic/async proxy 访问顺序, memory clobber 约束编译器重排.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [tensorMap,{x,y}],[src]: 按 descriptor 将 source tile 写到 global.
// "l" 是 tensor map 的 64 位地址, "r" 是两个 32 位元素坐标及 32 位 shared 地址.
#define TMA_STORE_2D(map, x, y, src) \
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" ::"l"(map), "r"(x), "r"(y), "r"(src) : "memory")
#define CP_ASYNC_BULK_COMMIT_GROUP() asm volatile("cp.async.bulk.commit_group;" ::: "memory")
// wait_group.read N 只等待旧 group 对 shared 源的读取完成, 此后源 buffer 可复用.
// 普通 wait_group N 等待整个写操作完成; "n" 为立即数组数.
#define CP_ASYNC_BULK_WAIT_GROUP_READ(n) asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(n) : "memory")
#define CP_ASYNC_BULK_WAIT_GROUP(n) asm volatile("cp.async.bulk.wait_group %0;" ::"n"(n) : "memory")

void make_map(CUtensorMap* map, int* base) {
    // 矩阵尺寸和 tile 为 {16,4} (列,行), 相邻行相距 64 字节, 无 swizzle.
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
    // generic proxy 填充 shared 后逐线程执行 async proxy fence, CTA 同步后 T0 才可启动 TMA store.
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    if (threadIdx.x == 0) {
        int ld_smem_A_r = 0;
        int ld_smem_A_c = 0;
        int st_gmem_O_r = 0;
        int st_gmem_O_c = 0;
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(s + ld_smem_A_r * 16 + ld_smem_A_c));
        // 一次写回 4x16 int32, global 目标坐标为 (列,行)=(0,0), 源为整个 shared tile.
        TMA_STORE_2D(&map, st_gmem_O_c, st_gmem_O_r, addr);
        CP_ASYNC_BULK_COMMIT_GROUP();
        CP_ASYNC_BULK_WAIT_GROUP_READ(0);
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
