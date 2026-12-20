/* demo-meta
{
  "id": "sm80.cuda.synchronization.syncwarp",
  "title": "Warp synchronization",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__syncwarp"
  ],
  "variants": [],
  "knowledge_points": [
    "__syncwarp orders shared memory writes among participating lanes."
  ],
  "prerequisites": [
    "sm80.cuda.memory.shared_memory",
    "sm80.cuda.execution.warp_size"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void syncwarp_kernel(int* out) {
    __shared__ int s[32];
    s[threadIdx.x] = threadIdx.x;
    // 同步 full-warp mask 指定的 lane, 并对它们的内存访问建立顺序.
    __syncwarp(0xffffffff);
    out[threadIdx.x] = s[threadIdx.x ^ 1];
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    syncwarp_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i ^ 1); });
    CUDA_CHECK(cudaFree(device));
}
