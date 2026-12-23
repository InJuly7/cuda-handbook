/* demo-meta
{
  "id": "sm80.combination.numeric.gumbel_noise",
  "title": "Guarded Gumbel transform",
  "stage": "sm80",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Clamping the inner logarithm at a positive epsilon produces finite noise even at a uniform sample of one."
  ],
  "prerequisites": [
    "sm80.ptx.numeric.lg2_approx"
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

__global__ void gumbel_noise_kernel(const float* in, float* out) {
    float u = in[threadIdx.x];
    // 对 -log(u) 设置正数下界, 使 u 为 1 时外层 log 仍然得到有限值.
    out[threadIdx.x] = -logf(fmaxf(-logf(u), 1e-20f));
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float(i + 1) / 32;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    gumbel_noise_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        float u = float(i + 1) / 32;
        return std::isfinite(host[i]) && std::abs(host[i] + std::log(std::fmax(-std::log(u), 1e-20f))) < 1e-5f;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
