/* demo-meta
{
  "id": "sm80.combination.numeric.rope_rmsnorm",
  "title": "RMSNorm followed by RoPE",
  "stage": "sm80",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "One warp normalizes both NeoX halves together and applies a rotation without materializing the intermediate."
  ],
  "prerequisites": [
    "sm80.combination.numeric.rope_neox",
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

__global__ void rope_rmsnorm_kernel(const float* in, float* out) {
    int i = threadIdx.x;
    float x = in[i], y = in[32 + i];
    // 同时统计 NeoX 两半的平方和, 旋转每对分量时使用相同的归一化因子.
    float ss = x * x + y * y;
    for (int d = 16; d; d /= 2) ss += __shfl_xor_sync(0xffffffff, ss, d);
    float inv = rsqrtf(ss / 64 + 1e-6f);
    out[i] = -y * inv;
    out[i + 32] = x * inv;
}
int main() {
    float host[64]{}, *device = nullptr;
    float host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i < 32 ? i + 1 : 2 * (i - 32) + 3;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    rope_rmsnorm_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    float s = 0;
    for (int i = 0; i < 32; ++i) s += (i + 1) * (i + 1) + (2 * i + 3) * (2 * i + 3);
    float inv = 1 / std::sqrt(s / 64 + 1e-6f);
    verify::check_indices(32, [&](int i) { return std::abs(host[i] + (2 * i + 3) * inv) < 1e-5f && std::abs(host[i + 32] - (i + 1) * inv) < 1e-5f; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
