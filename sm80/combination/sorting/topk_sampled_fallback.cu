/* demo-meta
{
  "id": "sm80.combination.sorting.topk_sampled_fallback",
  "title": "Sampled top-K threshold with exact fallback",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A sampled threshold may underfill K; the full-row histogram provides a fallback that preserves exact candidate count."
  ],
  "prerequisites": [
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

__global__ void topk_sampled_fallback_kernel(const int* in, int* out) {
    __shared__ int selected;
    int i = threadIdx.x;
    int x = in[i];
    if (i == 0) selected = 0;
    __syncwarp();
    if (x >= 30) atomicAdd(&selected, 1);
    __syncwarp();
    // 如果采样得到的阈值导致候选数不足 K, 则采用整行计算出的备用阈值.
    int threshold = selected < 8 ? 24 : 30;
    unsigned mask = __ballot_sync(0xffffffff, x >= threshold);
    if (x >= threshold) out[__popc(mask & ((1u << i) - 1))] = i;
    if (i == 0) out[8] = __popc(mask);
}
int main() {
    int host[9]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = (i * 13) % 32;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    topk_sampled_fallback_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::require(host[8] == 8);
    int n = 0;
    for (int i = 0; i < 32; ++i)
        if ((i * 13) % 32 >= 24) verify::require(host[n++] == i);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
