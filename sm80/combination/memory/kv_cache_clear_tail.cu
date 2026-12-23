/* demo-meta
{
  "id": "sm80.combination.memory.kv_cache_clear_tail",
  "title": "Clear unused cache rows",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A warp clears only the unused tail of an allocated cache page, preserving all live rows."
  ],
  "prerequisites": [
    "sm80.combination.memory.paged_kv_cache"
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

__global__ void kv_cache_clear_tail_kernel(int* out) {
    int i = threadIdx.x;
    // 只清除当前 cache page 的尾部, 保留每行 8 个元素的前两行有效数据.
    if (i / 8 >= 2) out[i] = 0;
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    for (int i = 0; i < 32; ++i) host[i] = i + 1;
    CUDA_CHECK(cudaMemcpy(device, host, sizeof(host), cudaMemcpyHostToDevice));

    kv_cache_clear_tail_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i < 16 ? i + 1 : 0; });

    CUDA_CHECK(cudaFree(device));
}
