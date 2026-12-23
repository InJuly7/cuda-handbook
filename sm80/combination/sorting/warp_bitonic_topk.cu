/* demo-meta
{
  "id": "sm80.combination.sorting.warp_bitonic_topk",
  "title": "Warp bitonic candidate selection",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Shuffle-based compare-exchange sorts values descending with deterministic index tie-breaking to retain top candidates."
  ],
  "prerequisites": [
    "sm80.cuda.warp.shfl_xor_sync"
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

__global__ void warp_bitonic_topk_kernel(const int* in, int* out) {
    int i = threadIdx.x;
    int key = in[i], index = i;
    for (int k = 2; k <= 32; k *= 2)
        for (int j = k / 2; j; j /= 2) {
            int v = __shfl_xor_sync(0xffffffff, key, j), p = __shfl_xor_sync(0xffffffff, index, j);
            // 同时比较分数和原始索引, 使相同分数的排序结果确定.
            bool partner_better = v > key || (v == key && p < index);
            // 根据当前 bitonic 阶段和 lane 位置决定 compare-exchange 的方向.
            bool want_better = ((i & k) == 0) == ((i & j) == 0);
            if (partner_better == want_better) {
                key = v;
                index = p;
            }
        }
    out[i] = index;
}
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = (i * 7) % 13;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    warp_bitonic_topk_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        int rank = 0, p = host[i];
        if (p < 0 || p >= 32) return false;
        for (int j = 0; j < 32; ++j) rank += ((j * 7) % 13 > (p * 7) % 13 || ((j * 7) % 13 == (p * 7) % 13 && j < p));
        return rank == i;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
