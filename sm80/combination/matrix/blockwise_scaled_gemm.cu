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

__global__ void blockwise_scaled_gemm_kernel(float* out) {
    int i = threadIdx.x, row = i / 8, col = i % 8;
    float sum = 0;
    for (int block = 0; block < 2; ++block) {
        int p = 0;
        for (int k = 0; k < 4; ++k) p += (row + k + 1) * (col + k + block + 1);
        float sx = .5f * (block + 1), sw = col % 2 ? 2.f : 1.f;
        // 每个 K block 的部分点积先乘对应 scale, 再累加到输出.
        sum += p * sx * sw;
    }
    out[i] = sum;
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    blockwise_scaled_gemm_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        float sum = 0;
        for (int k = 0; k < 8; ++k) sum += (i / 8 + k % 4 + 1) * (i % 8 + k % 4 + k / 4 + 1) * (.5f * (k / 4 + 1)) * (i % 2 ? 2.f : 1.f);
        return sum;
    });

    CUDA_CHECK(cudaFree(device));
}
