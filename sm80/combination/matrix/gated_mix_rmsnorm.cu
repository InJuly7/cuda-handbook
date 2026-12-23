/* demo-meta
{
  "id": "sm80.combination.matrix.gated_mix_rmsnorm",
  "title": "Gated mix with fused RMS normalization",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "The mixed hidden value is retained in registers and used directly for row RMS normalization."
  ],
  "prerequisites": [
    "sm80.combination.matrix.gated_channel_mix",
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

__global__ void gated_mix_rmsnorm_kernel(const float* in, float w0, float w1, float* out) {
    int i = threadIdx.x;
    // 将加权混合值保留在寄存器中, 同时用于 RMS 统计和归一化输出.
    float y = w0 * in[i] + w1 * in[32 + i], s = y * y;
    for (int d = 16; d; d /= 2) s += __shfl_xor_sync(0xffffffff, s, d);
    out[i] = y * rsqrtf(s / 32 + 1e-5f);
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i < 32 ? i + 1 : i - 32 + 5;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    gated_mix_rmsnorm_kernel<<<1, 32>>>(device_in, .25f, .75f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    float ss = 0;
    for (int i = 0; i < 32; ++i) ss += (i + 4) * (i + 4);
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - (i + 4) / std::sqrt(ss / 32 + 1e-5f)) < 1e-5f; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
