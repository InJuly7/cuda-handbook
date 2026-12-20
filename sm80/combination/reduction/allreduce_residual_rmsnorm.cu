/* demo-meta
{
  "id": "sm80.combination.reduction.allreduce_residual_rmsnorm",
  "title": "Reduce, residual add and RMSNorm",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A reduced activation and residual feed one row norm in registers and the weighted result is stored once."
  ],
  "prerequisites": [
    "sm80.combination.reduction.two_shot_allreduce",
    "sm80.combination.reduction.rmsnorm"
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

__global__ void allreduce_residual_rmsnorm_kernel(float* out) {
    int i = threadIdx.x;
    // 先合并逻辑 rank 的贡献与 residual, 再计算整行的 RMS.
    float x = float(i % 8 + 1) + float(i % 8 + 3) + 1;
    float s = x * x;
    for (int d = 16; d; d /= 2) s += __shfl_xor_sync(0xffffffff, s, d);
    out[i] = x * rsqrtf(s / 32 + 1e-5f) * (i % 2 + 1);
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    allreduce_residual_rmsnorm_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    float s = 0;
    for (int i = 0; i < 32; ++i) {
        float x = 2 * (i % 8) + 5;
        s += x * x;
    }
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - (2 * (i % 8) + 5) * (i % 2 + 1) / std::sqrt(s / 32 + 1e-5f)) < 1e-5f; });

    CUDA_CHECK(cudaFree(device));
}
