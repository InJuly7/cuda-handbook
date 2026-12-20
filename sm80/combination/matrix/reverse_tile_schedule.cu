/* demo-meta
{
  "id": "sm80.combination.matrix.reverse_tile_schedule",
  "title": "Reverse zigzag tile traversal",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Successive persistent workers cover tiles in alternating directions while preserving a one-to-one work assignment."
  ],
  "prerequisites": [
    "sm80.combination.execution.persistent_work_queue"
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

__global__ void reverse_tile_schedule_kernel(int* out) {
    int i = blockIdx.x;
    for (int row = 0; row < 4; ++row) {
        // 相邻行使用相反的 tile 遍历方向, 保证每个 tile 对应一个 worker.
        int col = row % 2 ? 3 - i : i;
        if (threadIdx.x == 0) out[row * 4 + col] = i;
    }
}
int main() {
    int host[16]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    reverse_tile_schedule_kernel<<<4, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i / 4 % 2 ? 3 - i % 4 : i % 4; });

    CUDA_CHECK(cudaFree(device));
}
