/* demo-meta
{
  "id": "sm80.combination.matrix.splitk_reduce",
  "title": "Split-K partial GEMM reduction",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Accumulators for disjoint K segments can be reduced into the same output element."
  ],
  "prerequisites": [
    "sm80.combination.matrix.matmul_tiled"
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

__global__ void splitk_reduce_kernel(float* out) {
    int i = threadIdx.x, row = i / 8, col = i % 8;
    // 分别累加两个互不重叠的 K 区间, 最后对部分结果求和.
    float parts[2] = {0, 0};
    for (int k = 0; k < 8; ++k) parts[k / 4] += (row + k + 1) * (col - k + 2);
    out[i] = parts[0] + parts[1];
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    splitk_reduce_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        float s = 0;
        for (int k = 0; k < 8; ++k) s += (i / 8 + k + 1) * (i % 8 - k + 2);
        return s;
    });

    CUDA_CHECK(cudaFree(device));
}
