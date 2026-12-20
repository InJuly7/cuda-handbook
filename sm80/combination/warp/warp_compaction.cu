/* demo-meta
{
  "id": "sm80.combination.warp.warp_compaction",
  "title": "Warp predicate compaction",
  "stage": "sm80",
  "kind": "combination",
  "topic": "warp",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Ballot plus population count produces a unique compacted index for every selected lane, a building block for partitioning points."
  ],
  "prerequisites": [
    "sm80.cuda.warp.ballot_sync",
    "sm80.cuda.numeric.popc",
    "sm80.combination.sorting.radix_partition"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    492,
    495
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

__global__ void warp_compaction_kernel(const int* in, int* out) {
    unsigned t = threadIdx.x;
    bool keep = in[t] > 0;
    unsigned mask = __ballot_sync(0xffffffff, keep);
    // 统计索引更小的入选 lane 数量, 得到稳定且唯一的紧凑输出位置.
    if (keep) out[__popc(mask & ((1u << t) - 1))] = in[t];
    if (t == 0) out[32] = __popc(mask);
}
int main() {
    int source[32]{}, result[33]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 32; ++i) source[i] = i % 5 - 2;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    warp_compaction_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int expected[32], count = 0;
    for (int x : source)
        if (x > 0) expected[count++] = x;
    verify::equal(result, expected, count);
    verify::require(result[32] == count);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
