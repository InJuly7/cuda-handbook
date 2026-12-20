/* demo-meta
{
  "id": "sm80.combination.execution.vector_add",
  "title": "Vector addition over a partial final block",
  "stage": "sm80",
  "kind": "combination",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Independent output elements are calculated by parallel threads; ceil division covers all elements and the final block guards excess lanes."
  ],
  "prerequisites": [
    "sm80.combination.execution.predicated_tail",
    "sm80.cuda.runtime.memcpy"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    46,
    67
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

__global__ void vector_add_kernel(const int* a, const int* b, int* result, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // 每个有效线程独立计算一对对应的输入元素之和.
    if (i < n) result[i] = a[i] + b[i];
}

int main() {
    constexpr int n = 77;
    int a[n], b[n], host[n]{}, *da = nullptr, *db = nullptr, *out = nullptr;
    for (int i = 0; i < n; ++i) {
        a[i] = i % 13 - 5;
        b[i] = 2 * i;
    }
    CUDA_CHECK(cudaMalloc(&da, sizeof(a)));
    CUDA_CHECK(cudaMalloc(&db, sizeof(b)));
    CUDA_CHECK(cudaMalloc(&out, sizeof(host)));
    CUDA_CHECK(cudaMemcpy(da, a, sizeof(a), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b, sizeof(b), cudaMemcpyHostToDevice));
    vector_add_kernel<<<(n + 31) / 32, 32>>>(da, db, out, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, out, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return a[i] + b[i]; });
    CUDA_CHECK(cudaFree(da));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(out));
}
