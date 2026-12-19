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

#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define MBARRIER_TRY_WAIT_PARITY(done, addr)                              \
    asm volatile(                                                         \
        "{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0;" \
        " selp.u32 %0, 1, 0, p; }"                                        \
        : "=r"(done)                                                      \
        : "r"(addr)                                                       \
        : "memory")
#define MBARRIER_ARRIVE_EXPECT_TX(bar, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "n"(bytes) : "memory")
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

__global__ void tma_load_kernel(const __grid_constant__ CUtensorMap map, int* output) {
    __shared__ __align__(128) int s[64];
    __shared__ __align__(8) unsigned long long barrier;
    if (threadIdx.x == 0) {
        unsigned bar = init_barrier(&barrier);
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(s));
        MBARRIER_ARRIVE_EXPECT_TX(bar, 256);
        TMA_LOAD_2D(addr, &map, 0, 0, bar);
        wait_barrier(bar);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 64; i += 32) output[i] = s[i];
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
