/* demo-meta
{
  "id": "sm80.combination.sparse.spmv_jds",
  "title": "Jagged diagonal sparse multiply",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sparse",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Rows are sorted by nonzero count and packed by diagonal; the permutation restores the original output order."
  ],
  "prerequisites": [
    "sm80.combination.sparse.spmv_ell",
    "sm80.combination.sorting.radix_sort"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    337,
    339
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void spmv_jds_kernel(const int* in, int* out) {
    int t = threadIdx.x;
    if (t >= 5) return;
    int sum = 0;
    for (int diag = 0; diag < 3; ++diag) {
        // 每条 jagged diagonal 存储具有对应非零元素的行.
        int begin = in[10 + diag], end = in[11 + diag];
        if (begin + t < end) sum += in[21 + begin + t] * in[in[14 + begin + t]];
    }
    // 通过行置换将结果写回原始行位置.
    out[in[5 + t]] = sum;
}
int main() {
    int source[28]{}, result[5]{};
    int *input = nullptr, *output = nullptr;
    int v[28] = {1, 2, 3, 4, 5, 3, 0, 2, 4, 1, 0, 4, 6, 7, 1, 1, 0, 2, 2, 4, 4, 3, 2, 8, 5, 1, 2, 4};
    for (int i = 0; i < 28; ++i) source[i] = v[i];
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    spmv_jds_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    const int expected[5] = {14, 0, 8, 29, 15};
    verify::equal(result, expected);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
