/* demo-meta
{
  "id": "sm80.combination.sparse.spmv_coo",
  "title": "COO sparse matrix-vector multiply",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sparse",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each nonzero produces a contribution; atomic addition combines nonzeros targeting the same row."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    324,
    328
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

__global__ void spmv_coo_kernel(const int* in, int* out) {
    int t = threadIdx.x;
    // 每个 COO 非零元素带有行列索引, 将其乘积原子累加到对应输出行.
    if (t < 7) atomicAdd(out + in[5 + t], in[19 + t] * in[in[12 + t]]);
}
int main() {
    int source[26]{}, result[5]{};
    int *input = nullptr, *output = nullptr;
    int v[26] = {1, 2, 3, 4, 5, 0, 0, 2, 3, 3, 3, 4, 1, 4, 0, 1, 2, 4, 2, 2, 2, 8, 3, 1, 4, 5};
    for (int i = 0; i < 26; ++i) source[i] = v[i];
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    spmv_coo_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    const int expected[5] = {14, 0, 8, 29, 15};
    verify::equal(result, expected);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
