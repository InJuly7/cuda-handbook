/* demo-meta
{
  "id": "sm80.combination.sorting.radix_sort",
  "title": "Stable two-bit radix sort",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each two-bit pass uses four stable bucket ballots and a shared-memory reorder; the final index order sorts all key bits."
  ],
  "prerequisites": [
    "sm80.combination.sorting.radix_partition",
    "sm80.cuda.synchronization.syncwarp"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    312,
    317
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

__global__ void radix_sort_kernel(const int* in, int* out) {
    __shared__ int positions[32];
    unsigned t = threadIdx.x, key = in[t], original = t;
    for (int shift = 0; shift < 6; shift += 2) {
        unsigned digit = (key >> shift) & 3, rank = 0, before = (1u << t) - 1;
        // 统计之前 digit bucket 以及当前 bucket 中前面 lane 的记录数, 得到稳定的目标位置.
        for (unsigned bin = 0; bin < 4; ++bin) {
            unsigned mask = __ballot_sync(0xffffffff, digit == bin);
            if (bin < digit)
                rank += __popc(mask);
            else if (bin == digit)
                rank += __popc(mask & before);
        }
        positions[rank] = original;
        __syncwarp();
        original = positions[t];
        key = in[original];
        __syncwarp();
    }
    out[t] = original;
}
int main() {
    int source[32]{}, result[32]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 32; ++i) source[i] = (i * 17 + 11) % 23;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    radix_sort_kernel<<<1, 32>>>(input, output);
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
