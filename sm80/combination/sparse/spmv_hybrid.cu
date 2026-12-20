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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// 处理固定宽度的 ELL 部分, 每个线程计算一行输出.
__global__ void spmv_hybrid_kernel(const int* in, int* out) {
    int r = threadIdx.x;
    if (r < 5) out[r] = in[10 + r] * in[in[5 + r]];
}
// 将剩余 COO 非零元素累加到已有的 ELL 结果.
__global__ void spmv_hybrid_overflow_kernel(const int* in, int* out) {
    int t = threadIdx.x;
    if (t < 3) atomicAdd(out + in[15 + t], in[21 + t] * in[in[18 + t]]);
}
int main() {
    int source[24]{}, result[5]{};
    int *input = nullptr, *output = nullptr;
    int v[24] = {1, 2, 3, 4, 5, 1, 0, 0, 1, 2, 2, 0, 8, 3, 5, 0, 3, 3, 4, 2, 4, 2, 1, 4};
    for (int i = 0; i < 24; ++i) source[i] = v[i];
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    spmv_hybrid_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    spmv_hybrid_overflow_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    const int expected[5] = {14, 0, 8, 29, 15};
    verify::equal(result, expected);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
