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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void vector_add_kernel(const int* a, const int* b, int* result, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) result[i] = a[i] + b[i];
}

int main() {
    constexpr int n = 77;
    int a[n], b[n], host[n]{}, *da = nullptr, *db = nullptr, *out = nullptr;
    for (int i = 0; i < n; ++i) {
        a[i] = i % 13 - 5;
        b[i] = 2 * i;
    }
    check(cudaMalloc(&da, sizeof(a)));
    check(cudaMalloc(&db, sizeof(b)));
    check(cudaMalloc(&out, sizeof(host)));
    check(cudaMemcpy(da, a, sizeof(a), cudaMemcpyHostToDevice));
    check(cudaMemcpy(db, b, sizeof(b), cudaMemcpyHostToDevice));
    vector_add_kernel<<<(n + 31) / 32, 32>>>(da, db, out, n);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, out, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return a[i] + b[i]; });
    check(cudaFree(da));
    check(cudaFree(db));
    check(cudaFree(out));
}
