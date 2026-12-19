/* demo-meta
{
  "id": "sm80.combination.sparse.spmv_hybrid",
  "title": "Hybrid ELL-COO sparse multiply",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sparse",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A fixed ELL width handles common nonzeros; overflow COO entries accumulate separately after the first kernel."
  ],
  "prerequisites": [
    "sm80.combination.sparse.spmv_coo",
    "sm80.combination.sparse.spmv_ell"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    336,
    337
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void spmv_hybrid_kernel(const int* in, int* out) {
    int r = threadIdx.x;
    if (r < 5) out[r] = in[10 + r] * in[in[5 + r]];
}
__global__ void spmv_hybrid_overflow_kernel(const int* in, int* out) {
    int t = threadIdx.x;
    if (t < 3) atomicAdd(out + in[15 + t], in[21 + t] * in[in[18 + t]]);
}
int main() {
    int source[24]{}, result[5]{};
    int *input = nullptr, *output = nullptr;
    int v[24] = {1, 2, 3, 4, 5, 1, 0, 0, 1, 2, 2, 0, 8, 3, 5, 0, 3, 3, 4, 2, 4, 2, 1, 4};
    for (int i = 0; i < 24; ++i) source[i] = v[i];
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    spmv_hybrid_kernel<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    spmv_hybrid_overflow_kernel<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    const int expected[5] = {14, 0, 8, 29, 15};
    verify::equal(result, expected);
    check(cudaFree(input));
    check(cudaFree(output));
}
