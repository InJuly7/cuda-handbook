/* demo-meta
{
  "id": "sm80.combination.numeric.activation_functions",
  "title": "Sigmoid, ReLU and softplus",
  "stage": "sm80",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A shared exponential/log implementation computes three nonlinear activations."
  ],
  "prerequisites": [
    "sm80.ptx.numeric.ex2_approx",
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

__global__ void activation_functions_kernel(const float* in, float* out) {
    float x = in[threadIdx.x];
    // 对同一个输入分别计算 sigmoid, ReLU 和 softplus 激活函数.
    out[3 * threadIdx.x] = 1 / (1 + expf(-x));
    out[3 * threadIdx.x + 1] = fmaxf(x, 0);
    out[3 * threadIdx.x + 2] = log1pf(expf(x));
}
int main() {
    float host[96]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float(i - 16) / 4;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    activation_functions_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        float x = float(i - 16) / 4;
        return std::abs(host[3 * i] - 1 / (1 + std::exp(-x))) < 1e-5f && host[3 * i + 1] == std::fmax(x, 0.f) &&
               std::abs(host[3 * i + 2] - std::log1p(std::exp(x))) < 1e-5f;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
