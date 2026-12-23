/* demo-meta
{
  "id": "sm80.combination.sorting.histogram_rank_threshold",
  "title": "Find a rank threshold with histogram prefix sums",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A bin prefix locates the first bin containing a target rank and yields the number strictly above its boundary."
  ],
  "prerequisites": [
    "sm80.combination.histogram.histogram_private",
    "sm80.combination.scan.kogge_stone"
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

__global__ void histogram_rank_threshold_kernel(const int* in, int* out) {
    __shared__ int h[8];
    int lane = threadIdx.x;
    if (lane < 8) h[lane] = 0;
    __syncwarp();
    atomicAdd(&h[in[lane]], 1);
    __syncwarp();
    int v = lane < 8 ? h[lane] : 0, s = v;
    for (int d = 1; d < 32; d *= 2) {
        int p = __shfl_up_sync(0xffffffff, s, d);
        if (lane >= d) s += p;
    }
    // 目标 rank 位于 exclusive 前缀和 <= rank 且 inclusive 前缀和 > rank 的 bin 中.
    if (lane < 8 && s - v <= 10 && s > 10) {
        out[0] = lane;
        out[1] = s - v;
        out[2] = v;
    }
}
int main() {
    int host[3]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i % 8;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    histogram_rank_threshold_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    const int ref[] = {2, 8, 4};
    verify::equal(host, ref);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
