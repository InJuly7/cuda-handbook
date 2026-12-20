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

__global__ void stem_frobenius_epilogue_kernel(float* out) {
    int i = threadIdx.x, r = i / 8, col = i % 8;
    float score = 0;
    for (int k = 0; k < 4; ++k) score += (r + k + 1) * (col + k + 1);
    // 对点积应用 scale 和逐列 bias, 再屏蔽因果边界之外的列.
    out[i] = col <= r + 2 ? score / 16 + col * .25f : -INFINITY;
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    stem_frobenius_epilogue_kernel<<<1, 32>>>(device);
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
}
