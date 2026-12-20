/* demo-meta
{
  "id": "sm80.cuda.warp.shfl_xor_sync",
  "title": "shfl xor sync",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "warp",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__shfl_xor_sync"
  ],
  "variants": [],
  "knowledge_points": [
    "XOR shuffle exchanges paired lane registers."
  ],
  "prerequisites": [
    "sm80.cuda.warp.active_mask"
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

// 将索引与 1 做 XOR, 在相邻的偶数和奇数 lane 之间交换寄存器值.
__global__ void shfl_xor_sync_kernel(int* out) { out[threadIdx.x] = __shfl_xor_sync(0xffffffff, int(threadIdx.x), 1); }

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    shfl_xor_sync_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i ^ 1); });
    CUDA_CHECK(cudaFree(device));
}
