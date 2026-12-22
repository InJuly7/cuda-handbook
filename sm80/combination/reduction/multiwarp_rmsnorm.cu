/* demo-meta
{
  "id": "sm80.combination.reduction.multiwarp_rmsnorm",
  "title": "Multi-warp RMS normalization",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Warp reductions spill only a sum per warp to shared memory before normalization."
  ],
  "prerequisites": [
    "sm80.combination.reduction.rmsnorm",
    "sm80.combination.reduction.block_reduction"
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

__global__ void multiwarp_rmsnorm_kernel(float* out) {
    __shared__ float partial[4];
    int t = threadIdx.x;
    float x = float(t % 13 - 6), s = x * x;
    // 每个 warp 用 XOR shuffle 归约 32 个平方值, 所有 lane 最终得到本 warp 的平方和.
    for (int d = 16; d; d /= 2) s += __shfl_xor_sync(0xffffffff, s, d);
    // 每个 warp 只写出一个平方和, 合并后得到整个 block 的 RMS.
    if (t % 32 == 0) partial[t / 32] = s;
    __syncthreads();
    s = 0;
    for (int i = 0; i < 4; ++i) s += partial[i];
    // RMSNorm 使用 x / sqrt(sum(x^2)/N + eps), eps 防止全零输入导致除零.
    out[t] = x * rsqrtf(s / 128 + 1e-5f);
}
int main() {
    float host[128]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    multiwarp_rmsnorm_kernel<<<1, 128>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    float s = 0;
    for (int i = 0; i < 128; ++i) {
        float x = float(i % 13 - 6);
        s += x * x;
    }
    verify::check_indices(128, [&](int i) { return std::abs(host[i] - (i % 13 - 6) / std::sqrt(s / 128 + 1e-5f)) < 1e-5f; });

    CUDA_CHECK(cudaFree(device));
}
