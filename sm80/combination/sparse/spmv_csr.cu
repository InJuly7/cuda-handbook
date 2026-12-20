/* demo-meta
{
  "id": "sm80.combination.sparse.spmv_csr",
  "title": "CSR sparse matrix-vector multiply",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sparse",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "CSR row offsets delimit contiguous nonzeros, so one lane accumulates one row and empty rows produce zero."
  ],
  "prerequisites": [
    "sm80.combination.sparse.spmv_coo",
    "sm80.cuda.memory.thread_private"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    329,
    331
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

__global__ void spmv_csr_kernel(const int* in, int* out) {
    int r = threadIdx.x;
    if (r >= 5) return;
    int sum = 0;
    // CSR 中相邻两个行偏移确定该行所有非零元素的范围.
    for (int k = in [5 + r]; k < in[6 + r]; ++k) sum += in[18 + k] * in[in[11 + k]];
    out[r] = sum;
}
int main() {
    int source[25]{}, result[5]{};
    int *input = nullptr, *output = nullptr;
    int v[25] = {1, 2, 3, 4, 5, 0, 2, 2, 3, 6, 7, 1, 4, 0, 1, 2, 4, 2, 2, 2, 8, 3, 1, 4, 5};
    for (int i = 0; i < 25; ++i) source[i] = v[i];
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    spmv_csr_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    const int expected[5] = {14, 0, 8, 29, 15};
    verify::equal(result, expected);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
