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

__global__ void allreduce_residual_rmsnorm_kernel(const float* rank0, const float* rank1, const float* residual, const float* weight, float* out) {
    int i = threadIdx.x;
    // 先合并逻辑 rank 的贡献与 residual, 再计算整行的 RMS.
    float x = rank0[i] + rank1[i] + residual[i];
    float s = x * x;
    for (int d = 16; d; d /= 2) s += __shfl_xor_sync(0xffffffff, s, d);
    out[i] = x * rsqrtf(s / 32 + 1e-5f) * weight[i];
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_rank0[32];
    for (int i = 0; i < 32; ++i) host_rank0[i] = i % 8 + 1;
    float* device_rank0 = nullptr;
    CUDA_CHECK(cudaMalloc(&device_rank0, sizeof(host_rank0)));
    CUDA_CHECK(cudaMemcpy(device_rank0, host_rank0, sizeof(host_rank0), cudaMemcpyHostToDevice));
    float host_rank1[32];
    for (int i = 0; i < 32; ++i) host_rank1[i] = i % 8 + 3;
    float* device_rank1 = nullptr;
    CUDA_CHECK(cudaMalloc(&device_rank1, sizeof(host_rank1)));
    CUDA_CHECK(cudaMemcpy(device_rank1, host_rank1, sizeof(host_rank1), cudaMemcpyHostToDevice));
    float host_residual[32];
    for (int i = 0; i < 32; ++i) host_residual[i] = 1.f;
    float* device_residual = nullptr;
    CUDA_CHECK(cudaMalloc(&device_residual, sizeof(host_residual)));
    CUDA_CHECK(cudaMemcpy(device_residual, host_residual, sizeof(host_residual), cudaMemcpyHostToDevice));
    float host_weight[32];
    for (int i = 0; i < 32; ++i) host_weight[i] = i % 2 + 1;
    float* device_weight = nullptr;
    CUDA_CHECK(cudaMalloc(&device_weight, sizeof(host_weight)));
    CUDA_CHECK(cudaMemcpy(device_weight, host_weight, sizeof(host_weight), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    allreduce_residual_rmsnorm_kernel<<<1, 32>>>(device_rank0, device_rank1, device_residual, device_weight, device);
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
    CUDA_CHECK(cudaFree(device_rank0));
    CUDA_CHECK(cudaFree(device_rank1));
    CUDA_CHECK(cudaFree(device_residual));
    CUDA_CHECK(cudaFree(device_weight));
}
