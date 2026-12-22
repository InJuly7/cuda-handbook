/* demo-meta
{
  "id": "sm80.cuda.memory.atomic_or",
  "title": "atomicOr",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "atomicOr"
  ],
  "variants": [],
  "knowledge_points": [
    "Concurrent lanes set disjoint bits of one mask without lost updates."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void atomic_or_kernel(unsigned* out) {
    __shared__ unsigned mask;
    if (threadIdx.x == 0) mask = 0;
    __syncthreads();
    // 每个 lane 设置自己的 bit, 不会覆盖其他 lane 已经设置的 bit.
    // atomicOr(address, value) 原子地将旧值与 value 按位 OR, 返回旧值.
    // 32 个 lane 设置各自一位, 最终 mask 的 32 位全部为 1.
    atomicOr(&mask, 1u << threadIdx.x);
    __syncthreads();
    out[threadIdx.x] = mask;
}
int main() {
    unsigned host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    atomic_or_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0xffffffffu);

    CUDA_CHECK(cudaFree(device));
}
