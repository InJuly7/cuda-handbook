/* demo-meta
{
  "id": "sm80.combination.matrix.blockwise_scaled_gemm",
  "title": "Blockwise scaled partial GEMM",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each K tile has independent input and weight scales applied to its dot product before accumulation."
  ],
  "prerequisites": [
    "sm80.combination.matrix.splitk_reduce"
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

__global__ void blockwise_scaled_gemm_kernel(const int* A, const int* B, const float* scale_A, const float* scale_B, float* out) {
    int i = threadIdx.x, row = i / 8, col = i % 8;
    float sum = 0;
    for (int block = 0; block < 2; ++block) {
        int p = 0;
        for (int k = 0; k < 4; ++k) {
            int ld_gmem_A_r = row, ld_gmem_A_c = block * 4 + k;
            int ld_gmem_B_r = ld_gmem_A_c, ld_gmem_B_c = col;
            p += A[ld_gmem_A_r * 8 + ld_gmem_A_c] * B[ld_gmem_B_r * 8 + ld_gmem_B_c];
        }
        float sx = scale_A[block], sw = scale_B[col];
        // 每个 K block 的部分点积先乘对应 scale, 再累加到输出.
        sum += p * sx * sw;
    }
    out[i] = sum;
}
int main() {
    float host[32]{}, *device = nullptr;
    int host_A[32];
    for (int i = 0; i < 32; ++i) host_A[i] = i / 8 + i % 4 + 1;
    int* device_A = nullptr;
    CUDA_CHECK(cudaMalloc(&device_A, sizeof(host_A)));
    CUDA_CHECK(cudaMemcpy(device_A, host_A, sizeof(host_A), cudaMemcpyHostToDevice));
    int host_B[64];
    for (int i = 0; i < 64; ++i) host_B[i] = i % 8 + (i / 8) % 4 + i / 32 + 1;
    int* device_B = nullptr;
    CUDA_CHECK(cudaMalloc(&device_B, sizeof(host_B)));
    CUDA_CHECK(cudaMemcpy(device_B, host_B, sizeof(host_B), cudaMemcpyHostToDevice));
    float host_scale_A[2] = {.5f, 1.f};
    float* device_scale_A = nullptr;
    CUDA_CHECK(cudaMalloc(&device_scale_A, sizeof(host_scale_A)));
    CUDA_CHECK(cudaMemcpy(device_scale_A, host_scale_A, sizeof(host_scale_A), cudaMemcpyHostToDevice));
    float host_scale_B[8];
    for (int i = 0; i < 8; ++i) host_scale_B[i] = i % 2 ? 2.f : 1.f;
    float* device_scale_B = nullptr;
    CUDA_CHECK(cudaMalloc(&device_scale_B, sizeof(host_scale_B)));
    CUDA_CHECK(cudaMemcpy(device_scale_B, host_scale_B, sizeof(host_scale_B), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    blockwise_scaled_gemm_kernel<<<1, 32>>>(device_A, device_B, device_scale_A, device_scale_B, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        float sum = 0;
        for (int k = 0; k < 8; ++k) sum += (i / 8 + k % 4 + 1) * (i % 8 + k % 4 + k / 4 + 1) * (.5f * (k / 4 + 1)) * (i % 2 ? 2.f : 1.f);
        return sum;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_A));
    CUDA_CHECK(cudaFree(device_B));
    CUDA_CHECK(cudaFree(device_scale_A));
    CUDA_CHECK(cudaFree(device_scale_B));
}
