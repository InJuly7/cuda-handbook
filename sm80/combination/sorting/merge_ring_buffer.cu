/* demo-meta
{
  "id": "sm80.combination.sorting.merge_ring_buffer",
  "title": "Circular shared-memory merge buffers",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Four-output chunks load bounded input windows into shared ring slots indexed modulo capacity; co-rank locates each next record."
  ],
  "prerequisites": [
    "sm80.combination.sorting.merge_tiled",
    "sm80.cuda.synchronization.syncwarp"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    297,
    303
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

__global__ void merge_ring_buffer_kernel(const int* in, int* out) {
    __shared__ int a[8], b[8];
    int t = threadIdx.x;
    for (int start = 0; start < 29; start += 4) {
        int end = start + 4;
        if (end > 29) end = 29;
        // 对 chunk 的两端求 co-rank, 只将对应输入区间加载到取模索引的 shared slot 中.
        int a0 = co_rank(start, in, 15, in + 15, 14), a1 = co_rank(end, in, 15, in + 15, 14);
        int b0 = start - a0, b1 = end - a1;
        if (t < a1 - a0) a[(a0 + t) % 8] = in[a0 + t];
        if (t < b1 - b0) b[(b0 + t) % 8] = in[15 + b0 + t];
        __syncwarp();
        if (start + t < end) {
            int i = a0, j = b0;
            for (int rank = 0; rank < t; ++rank) {
                if (j == b1 || (i < a1 && a[i % 8] <= b[j % 8]))
                    ++i;
                else
                    ++j;
            }
            out[start + t] = (j == b1 || (i < a1 && a[i % 8] <= b[j % 8])) ? i : 15 + j;
        }
        __syncwarp();
    }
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
    merge_ring_buffer_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int i = 0, j = 0;
    verify::generated(result, [&](int) { return (j == 14 || (i < 15 && source[i] <= source[15 + j])) ? i++ : 15 + j++; });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
