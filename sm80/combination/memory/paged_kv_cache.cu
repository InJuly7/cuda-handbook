/* demo-meta
{
  "id": "sm80.combination.memory.paged_kv_cache",
  "title": "Paged KV-cache indexing",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Logical tokens in a sequence map through a page table to scattered physical cache slots."
  ],
  "prerequisites": [
    "sm80.combination.algorithms.scatter_gather"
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

__global__ void paged_kv_cache_kernel(int* out) {
    int lane = threadIdx.x;
    const int pages[3] = {2, 0, 3};
    if (lane < 16) out[lane] = -1;
    __syncwarp();
    if (lane < 10) {
        // 将逻辑 token 索引拆成页表索引和物理 page 内的偏移.
        int k = pages[lane / 4] * 4 + lane % 4;
        out[k] = 100 + lane;
    }
}
int main() {
    int host[16]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    paged_kv_cache_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    const int ref[] = {104, 105, 106, 107, -1, -1, -1, -1, 100, 101, 102, 103, 108, 109, -1, -1};
    verify::equal(host, ref);

    CUDA_CHECK(cudaFree(device));
}
