/* demo-meta
{
  "id": "sm80.combination.matrix.grouped_tile_map",
  "title": "Grouped GEMM tile map",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "One output task per valid expert tile records its expert and local tile, including experts with zero tiles."
  ],
  "prerequisites": [
    "sm80.combination.scan.expert_prefix_offsets"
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

__global__ void grouped_tile_map_kernel(const int* offsets, int* out) {
    int i = threadIdx.x;
    if (i < 5) {
        int g = 0;
        // 将线性 tile 索引映射到所属 expert 区间, 自动跳过 tile 数为 0 的 expert.
        while (i >= offsets[g + 1]) ++g;
        out[2 * i] = g;
        out[2 * i + 1] = i - offsets[g];
    }
}
int main() {
    int host[10]{}, *device = nullptr;
    int host_offsets[4] = {0, 2, 2, 5};
    int* device_offsets = nullptr;
    CUDA_CHECK(cudaMalloc(&device_offsets, sizeof(host_offsets)));
    CUDA_CHECK(cudaMemcpy(device_offsets, host_offsets, sizeof(host_offsets), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    grouped_tile_map_kernel<<<1, 32>>>(device_offsets, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    const int expect[] = {0, 0, 0, 1, 2, 0, 2, 1, 2, 2};
    verify::equal(host, expect);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_offsets));
}
