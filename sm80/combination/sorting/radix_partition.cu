/* demo-meta
{
  "id": "sm80.combination.sorting.radix_partition",
  "title": "Stable radix bit partition",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Ballot and popcount compute a stable destination rank within zero and one buckets, without atomics."
  ],
  "prerequisites": [
    "sm80.cuda.warp.ballot_sync",
    "sm80.cuda.numeric.popc",
    "sm80.combination.scan.scan_exclusive"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    308,
    311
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

__global__ void radix_partition_kernel(const int* in, int* out) {
    unsigned t = threadIdx.x;
    bool bit = in[t] & 1;
    unsigned ones = __ballot_sync(0xffffffff, bit), before = (1u << t) - 1;
    unsigned zeros_before = __popc(~ones & before);
    // 先放置 bit 为 0 的元素, 再放置 bit 为 1 的元素, 两组内部保持原 lane 顺序.
    unsigned rank = bit ? 32 - __popc(ones) + __popc(ones & before) : zeros_before;
    out[rank] = t;
}
int main() {
    int source[32]{}, result[32]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 32; ++i) source[i] = (i * 17 + 11) % 23;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    radix_partition_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int index[32];
    for (int i = 0; i < 32; ++i) index[i] = i;
    std::stable_sort(index, index + 32, [&](int a, int b) { return (source[a] & 1) < (source[b] & 1); });
    verify::equal(result, index);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
