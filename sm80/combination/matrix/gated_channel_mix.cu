/* demo-meta
{
  "id": "sm80.combination.matrix.gated_channel_mix",
  "title": "Gated channel mixing epilogue",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Four input channels are weighted by per-row gates and collapsed to a single hidden vector."
  ],
  "prerequisites": [
    "sm80.combination.matrix.paired_dot_product"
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

__global__ void gated_channel_mix_kernel(float* out) {
    int i = threadIdx.x;
    float y = 0;
    const float gate[] = {.125f, .25f, .125f, .5f};
    // 使用当前行的 gate 权重, 合并同一 hidden 位置上的四个通道.
    for (int k = 0; k < 4; ++k) y += gate[k] * (i + 2 * k);
    out[i] = y;
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    gated_channel_mix_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i + 4.f; });

    CUDA_CHECK(cudaFree(device));
}
