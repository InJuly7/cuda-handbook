/* demo-meta
{
  "id": "sm80.combination.memory.transpose_scale_layout",
  "title": "Group-padded scale layout transpose",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Row-major blockwise scales are transposed into tile-major stride with padding left untouched."
  ],
  "prerequisites": [
    "sm80.combination.memory.transpose_tiled",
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

__global__ void transpose_scale_layout_kernel(int* out) {
    int i = threadIdx.x;
    if (i < 24) out[i] = -1;
    __syncwarp();
    if (i < 18) {
        int row = i / 3, col = i % 3;
        // 按列以 stride 8 写入 scale, 保留六个逻辑行之后的 padding.
        out[col * 8 + row] = 10 * row + col;
    }
}
int main() {
    int host[24]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    transpose_scale_layout_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i % 8 < 6 ? 10 * (i % 8) + i / 8 : -1; });

    CUDA_CHECK(cudaFree(device));
}
