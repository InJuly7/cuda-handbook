/* demo-meta
{
  "id": "sm80.combination.sparse.spmv_ell",
  "title": "ELL sparse matrix-vector multiply",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sparse",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Column-major slot storage lets adjacent rows load adjacent entries; zero padding contributes nothing."
  ],
  "prerequisites": [
    "sm80.combination.sparse.spmv_csr",
    "sm80.combination.memory.transpose_tiled"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    332,
    335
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

__global__ void spmv_ell_kernel(const int* in, int* out) {
    int r = threadIdx.x;
    if (r >= 5) return;
    int sum = 0;
    for (int slot = 0; slot < 3; ++slot) {
        // ELL 按 slot 跨行连续存储, 使相邻 lane 能连续读取各行同一个 slot.
        int k = slot * 5 + r;
        sum += in[20 + k] * in[in[5 + k]];
    }
    out[r] = sum;
}
int main() {
    int source[35]{}, result[5]{};
    int *input = nullptr, *output = nullptr;
    int v[35] = {1, 2, 3, 4, 5, 1, 0, 0, 1, 2, 4, 0, 0, 2, 0, 0, 0, 0, 4, 0, 2, 0, 8, 3, 5, 2, 0, 0, 1, 0, 0, 0, 0, 4, 0};
    for (int i = 0; i < 35; ++i) source[i] = v[i];
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    spmv_ell_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    const int expected[5] = {14, 0, 8, 29, 15};
    verify::equal(result, expected);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
