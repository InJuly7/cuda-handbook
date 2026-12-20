/* demo-meta
{
  "id": "sm80.combination.sorting.merge_sort",
  "title": "Parallel bottom-up merge sort",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each level merges disjoint sorted runs in shared memory; equal keys preserve original index order."
  ],
  "prerequisites": [
    "sm80.combination.sorting.merge_corank",
    "sm80.cuda.synchronization.syncwarp"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    318,
    321
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void merge_sort_kernel(const int* in, int* out) {
    __shared__ int idx[2][32];
    int t = threadIdx.x, current = 0;
    idx[0][t] = t;
    __syncwarp();
    // 合并相邻两个长度为 width 的有序区间, 相同 key 优先选择左区间以保持稳定性.
    for (int width = 1; width < 32; width *= 2) {
        int base = (t / (2 * width)) * 2 * width;
        int position = t - base;
        int a = 0, b = 0, selected = 0;
        for (int k = 0; k <= position; ++k) {
            if (b == width || (a < width && in[idx[current][base + a]] <= in[idx[current][base + width + b]]))
                selected = idx[current][base + a++];
            else
                selected = idx[current][base + width + b++];
        }
        idx[current ^ 1][t] = selected;
        __syncwarp();
        current ^= 1;
    }
    out[t] = idx[current][t];
}
int main() {
    int source[32]{}, result[32]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 32; ++i) source[i] = (i * 17 + 11) % 23;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    merge_sort_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int index[32];
    for (int i = 0; i < 32; ++i) index[i] = i;
    std::stable_sort(index, index + 32, [&](int a, int b) { return source[a] < source[b]; });
    verify::equal(result, index);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
