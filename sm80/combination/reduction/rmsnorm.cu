/* demo-meta
{
  "id": "sm80.combination.reduction.rmsnorm",
  "title": "Warp RMS normalization",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Reduce sum of squares across the warp, then apply per-element scale weights."
  ],
  "prerequisites": [
    "sm80.combination.warp.warp_reduce",
    "sm80.cuda.numeric.rsqrtf"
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

__global__ void rmsnorm_kernel(float* out) {
    int lane = threadIdx.x;
    float x = float(lane + 1), ss = x * x;
    for (int d = 16; d; d /= 2) ss += __shfl_xor_sync(0xffffffff, ss, d);
    // 使用 sqrt(mean(x^2) + epsilon) 进行归一化, 再乘元素对应的权重.
    out[lane] = x * rsqrtf(ss / 32 + 1e-6f) * (lane % 3 + 1);
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    rmsnorm_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    float ss = 0;
    for (int i = 1; i <= 32; ++i) ss += i * i;
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - (i + 1) * (i % 3 + 1) / std::sqrt(ss / 32 + 1e-6f)) < 1e-5f; });

    CUDA_CHECK(cudaFree(device));
}
