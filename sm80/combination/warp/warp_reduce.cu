/* demo-meta
{
  "id": "sm80.combination.warp.warp_reduce",
  "title": "Warp shuffle reduction",
  "stage": "sm80",
  "kind": "combination",
  "topic": "warp",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "XOR shuffle tree sums one value from each lane; all 32 lanes receive the same sum."
  ],
  "prerequisites": [
    "sm80.cuda.warp.shfl_xor_sync"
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

__global__ void warp_reduce_kernel(int* out) {
    int value = threadIdx.x + 1;
    // 每轮 XOR 使用不同的 lane bit 交换部分和, 最终所有 lane 得到整个 warp 的和.
    for (int mask = 16; mask > 0; mask /= 2) value += __shfl_xor_sync(0xffffffff, value, mask);
    out[threadIdx.x] = value;
}
int main() {
    int *device = nullptr, host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    warp_reduce_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 528);
    CUDA_CHECK(cudaFree(device));
}
