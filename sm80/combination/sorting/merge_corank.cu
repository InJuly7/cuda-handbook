/* demo-meta
{
  "id": "sm80.combination.sorting.merge_corank",
  "title": "Stable parallel merge using co-rank",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Binary-search co-rank identifies the next item from two sorted arrays; equality favors the left input."
  ],
  "prerequisites": [
    "sm80.combination.execution.predicated_tail"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    281,
    289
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

__device__ int co_rank(int k, const int* a, int m, const int* b, int n) {
    int low = k > n ? k - n : 0, high = k < m ? k : m;
    while (low <= high) {
        int i = (low + high) / 2, j = k - i;
        if (i > 0 && j < n && a[i - 1] > b[j])
            high = i - 1;
        else if (j > 0 && i < m && b[j - 1] >= a[i])
            low = i + 1;
        else
            return i;
    }
    return -1;
}

__global__ void merge_corank_kernel(const int* in, int* out) {
    int k = threadIdx.x;
    if (k >= 29) return;
    const int* a = in;
    const int* b = in + 15;
    // Co-rank 将前 k 个输出拆成 A 的 i 个和 B 的 k-i 个, 下一元素相等时优先选择 A.
    int i = co_rank(k, a, 15, b, 14), j = k - i;
    out[k] = (j == 14 || (i < 15 && a[i] <= b[j])) ? i : 15 + j;
}
int main() {
    int source[29]{}, result[29]{};
    int *input = nullptr, *output = nullptr;
    int a[15] = {0, 1, 1, 3, 4, 4, 8, 10, 11, 13, 15, 16, 18, 20, 23};
    int b[14] = {1, 2, 2, 4, 6, 7, 8, 8, 12, 14, 16, 17, 19, 22};
    for (int i = 0; i < 15; ++i) source[i] = a[i];
    for (int i = 0; i < 14; ++i) source[15 + i] = b[i];
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    merge_corank_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int i = 0, j = 0;
    verify::generated(result, [&](int) { return (j == 14 || (i < 15 && source[i] <= source[15 + j])) ? i++ : 15 + j++; });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
