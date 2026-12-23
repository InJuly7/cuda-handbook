/* demo-meta
{
  "id": "sm80.combination.scan.expert_prefix_offsets",
  "title": "Expert prefix offsets and padded tiles",
  "stage": "sm80",
  "kind": "combination",
  "topic": "scan",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Exclusive token offsets and tile-rounded row offsets form compact and padded expert ranges."
  ],
  "prerequisites": [
    "sm80.combination.histogram.expert_route_counts",
    "sm80.combination.scan.scan_exclusive"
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

__global__ void expert_prefix_offsets_kernel(const int* counts, int* out) {
    int lane = threadIdx.x;
    if (lane < 4) {
        int tokens = 0, tiles = 0;
        for (int e = 0; e < lane; ++e) {
            tokens += counts[e];
            // 先把之前每个 expert 的行数向上取整到完整 tile, 再累加 padding 后的偏移.
            tiles += (counts[e] + 3) / 4;
        }
        out[2 * lane] = tokens;
        out[2 * lane + 1] = tiles * 4;
    }
}
int main() {
    int host[8]{}, *device = nullptr;
    int host_counts[4] = {3, 0, 5, 9};
    int* device_counts = nullptr;
    CUDA_CHECK(cudaMalloc(&device_counts, sizeof(host_counts)));
    CUDA_CHECK(cudaMemcpy(device_counts, host_counts, sizeof(host_counts), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    expert_prefix_offsets_kernel<<<1, 32>>>(device_counts, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    const int ref[] = {0, 0, 3, 4, 3, 4, 8, 12};
    verify::equal(host, ref);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_counts));
}
