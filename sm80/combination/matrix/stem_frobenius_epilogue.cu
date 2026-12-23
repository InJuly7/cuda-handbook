/* demo-meta
{
  "id": "sm80.combination.matrix.stem_frobenius_epilogue",
  "title": "STEM Frobenius score epilogue",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A scaled Q-flat dot K-flat product adds a per-K-block bias and excludes positions beyond the causal frontier."
  ],
  "prerequisites": [
    "sm80.combination.matrix.stem_sample_group_sum",
    "sm80.combination.reduction.stem_vbias_normalize"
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

__global__ void stem_frobenius_epilogue_kernel(const float* A, const float* B, const float* bias, float* out) {
    int i = threadIdx.x, r = i / 8, col = i % 8;
    float score = 0;
    for (int k = 0; k < 4; ++k) {
        int ld_gmem_A_r = r, ld_gmem_A_c = k;
        int ld_gmem_B_r = k, ld_gmem_B_c = col;
        score += A[ld_gmem_A_r * 4 + ld_gmem_A_c] * B[ld_gmem_B_r * 8 + ld_gmem_B_c];
    }
    // 对点积应用 scale 和逐列 bias, 再屏蔽因果边界之外的列.
    out[i] = col <= r + 2 ? score / 16 + bias[col] : -INFINITY;
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_A[16];
    for (int i = 0; i < 16; ++i) host_A[i] = i / 4 + i % 4 + 1;
    float* device_A = nullptr;
    CUDA_CHECK(cudaMalloc(&device_A, sizeof(host_A)));
    CUDA_CHECK(cudaMemcpy(device_A, host_A, sizeof(host_A), cudaMemcpyHostToDevice));
    float host_B[32];
    for (int i = 0; i < 32; ++i) host_B[i] = i / 8 + i % 8 + 1;
    float* device_B = nullptr;
    CUDA_CHECK(cudaMalloc(&device_B, sizeof(host_B)));
    CUDA_CHECK(cudaMemcpy(device_B, host_B, sizeof(host_B), cudaMemcpyHostToDevice));
    float host_bias[8];
    for (int i = 0; i < 8; ++i) host_bias[i] = i * .25f;
    float* device_bias = nullptr;
    CUDA_CHECK(cudaMalloc(&device_bias, sizeof(host_bias)));
    CUDA_CHECK(cudaMemcpy(device_bias, host_bias, sizeof(host_bias), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    stem_frobenius_epilogue_kernel<<<1, 32>>>(device_A, device_B, device_bias, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        int r = i / 8, col = i % 8;
        float s = 0;
        for (int k = 0; k < 4; ++k) s += (r + k + 1) * (col + k + 1);
        return col <= r + 2 ? host[i] == s / 16 + col * .25f : std::isinf(host[i]) && host[i] < 0;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_A));
    CUDA_CHECK(cudaFree(device_B));
    CUDA_CHECK(cudaFree(device_bias));
}
