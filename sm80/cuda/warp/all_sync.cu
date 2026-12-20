/* demo-meta
{
  "id": "sm80.cuda.warp.all_sync",
  "title": "all sync",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "warp",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__all_sync"
  ],
  "variants": [],
  "knowledge_points": [
    "All is false for every participating lane when one predicate is false."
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

// 只有 mask 中所有参与 lane 的谓词均为 true, 各参与 lane 才返回 true.
__global__ void all_sync_kernel(int* out) { out[threadIdx.x] = __all_sync(0xffffffff, threadIdx.x < 31); }

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    all_sync_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0);
    CUDA_CHECK(cudaFree(device));
}
