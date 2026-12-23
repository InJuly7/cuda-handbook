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

__global__ void paged_kv_cache_kernel(const int* pages, const int* in, int* out) {
    int lane = threadIdx.x;
    if (lane < 10) {
        // 将逻辑 token 索引拆成页表索引和物理 page 内的偏移.
        int k = pages[lane / 4] * 4 + lane % 4;
        out[k] = in[lane];
    }
}
int main() {
    int host[16]{}, *device = nullptr;
    int host_pages[3] = {2, 0, 3};
    int* device_pages = nullptr;
    CUDA_CHECK(cudaMalloc(&device_pages, sizeof(host_pages)));
    CUDA_CHECK(cudaMemcpy(device_pages, host_pages, sizeof(host_pages), cudaMemcpyHostToDevice));
    int host_in[10];
    for (int i = 0; i < 10; ++i) host_in[i] = 100 + i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0xff, sizeof(host)));

    paged_kv_cache_kernel<<<1, 32>>>(device_pages, device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    const int ref[] = {104, 105, 106, 107, -1, -1, -1, -1, 100, 101, 102, 103, 108, 109, -1, -1};
    verify::equal(host, ref);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_pages));
    CUDA_CHECK(cudaFree(device_in));
}
