/* demo-meta
{
  "id": "sm80.combination.algorithms.stem_prompt_budget",
  "title": "Absolute-position sparse attention budget",
  "stage": "sm80",
  "kind": "combination",
  "topic": "algorithms",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A schedule based on the full prompt length and an absolute query offset gives the same budget to a position regardless of chunking."
  ],
  "prerequisites": [
    "sm80.combination.matrix.stem_sparse_mask"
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

__global__ void stem_prompt_budget_kernel(int* out) {
    int i = threadIdx.x, absolute = 40 + i;
    constexpr int full = 100, base = 40;
    float alpha = .5f;
    // 使用 query 的绝对位置和完整 prompt 长度计算预算, 使结果不受 chunk 切分影响.
    float t = float(absolute - base) / (full - base - 1);
    out[i] = max(1, int(floorf(base + t * (base * alpha - base))));
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    stem_prompt_budget_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return int(std::floor(40.f + float(i) / 59 * (-20.f))); });

    CUDA_CHECK(cudaFree(device));
}
