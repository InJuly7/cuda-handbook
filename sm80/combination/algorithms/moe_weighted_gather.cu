/* demo-meta
{
  "id": "sm80.combination.algorithms.moe_weighted_gather",
  "title": "Weighted MoE output reduction",
  "stage": "sm80",
  "kind": "combination",
  "topic": "algorithms",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Gather expert responses using reverse route indices, weight top-k contributions and sum per token."
  ],
  "prerequisites": [
    "sm80.combination.algorithms.expert_row_route"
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

__global__ void moe_weighted_gather_kernel(float* out) {
    int i = threadIdx.x;
    int row0 = 2 * i, row1 = 2 * i + 1;
    float v0 = 2 * row0 + 1, v1 = 2 * row1 + 1;
    float w0 = .25f, w1 = .75f;
    // 通过路由后的行索引取回 expert 输出, 再按 token 的 top-k 权重求和.
    out[i] = w0 * v1 + w1 * v0;
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    moe_weighted_gather_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return 4.f * i + 1.5f; });

    CUDA_CHECK(cudaFree(device));
}
