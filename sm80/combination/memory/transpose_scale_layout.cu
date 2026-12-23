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

__global__ void transpose_scale_layout_kernel(const int* in, int* out) {
    int i = threadIdx.x;
    if (i < 18) {
        int row = i / 3, col = i % 3;
        // 按列以 stride 8 写入 scale, 保留六个逻辑行之后的 padding.
        out[col * 8 + row] = in[i];
    }
}
int main() {
    int host[24]{}, *device = nullptr;
    int host_in[18];
    for (int i = 0; i < 18; ++i) host_in[i] = 10 * (i / 3) + i % 3;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0xff, sizeof(host)));

    transpose_scale_layout_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i % 8 < 6 ? 10 * (i % 8) + i / 8 : -1; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
