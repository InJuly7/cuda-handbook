/* demo-meta
{
  "id": "sm80.combination.sorting.topk_equal_ties",
  "title": "Exact top-K tie backfill",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Only entries above the threshold and a bounded subset of equal entries are emitted, preserving exactly K results."
  ],
  "prerequisites": [
    "sm80.combination.warp.warp_compaction",
    "sm80.combination.sorting.histogram_rank_threshold"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void topk_equal_ties_kernel(const int* in, int* out) {
    int i = threadIdx.x;
    int score = in[i];
    unsigned above = __ballot_sync(0xffffffff, score > 2), equal = __ballot_sync(0xffffffff, score == 2);
    unsigned prior = (1u << i) - 1;
    if (score > 2)
        out[__popc(above & prior)] = i;
    else if (score == 2) {
        // 保留所有严格大于阈值的元素, 再选取恰好达到 K 个所需的等值元素.
        int offset = __popc(above) + __popc(equal & prior);
        if (offset < 11) out[offset] = i;
    }
}
int main() {
    int host[11]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i % 4;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    topk_equal_ties_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i < 8 ? 4 * i + 3 : 4 * (i - 8) + 2; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
