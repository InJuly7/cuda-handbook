/* demo-meta
{
  "id": "sm80.combination.numeric.silu_gate",
  "title": "SiLU gate and multiply",
  "stage": "sm80",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "SiLU of the gate is multiplied by the independent up activation before output quantization."
  ],
  "prerequisites": [
    "sm80.ptx.numeric.ex2_approx"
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

__global__ void silu_gate_kernel(float* out) {
    float g = float(int(threadIdx.x) - 16) / 8;
    float u = float(threadIdx.x % 5 + 1);
    // 先计算 SiLU(g) = g * sigmoid(g), 再乘独立的 up projection 值.
    out[threadIdx.x] = g / (1 + expf(-g)) * u;
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    silu_gate_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        float g = float(i - 16) / 8, u = float(i % 5 + 1);
        return std::abs(host[i] - g * u / (1 + std::exp(-g))) < 1e-5f;
    });

    CUDA_CHECK(cudaFree(device));
}
