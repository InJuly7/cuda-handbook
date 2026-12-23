/* demo-meta
{
  "id": "sm80.combination.algorithms.greedy_tile_schedule",
  "title": "Greedy decode tile load balancing",
  "stage": "sm80",
  "kind": "combination",
  "topic": "algorithms",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Largest-first assignment selects the least-loaded worker while recording exact coverage of all tasks."
  ],
  "prerequisites": [
    "sm80.combination.matrix.attention_tile_schedule"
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

__global__ void greedy_tile_schedule_kernel(const int* costs, int* out) {
    if (threadIdx.x == 0) {
        int load[3] = {0};
        // 按代价从大到小处理 tile, 每次分配给当前负载最低的 worker.
        for (int i = 0; i < 8; ++i) {
            int j = 0;
            for (int w = 1; w < 3; ++w)
                if (load[w] < load[j]) j = w;
            out[i] = j;
            load[j] += costs[i];
        }
        for (int w = 0; w < 3; ++w) out[8 + w] = load[w];
    }
}
int main() {
    int host[11]{}, *device = nullptr;
    int host_costs[8] = {8, 7, 6, 5, 4, 3, 2, 1};
    int* device_costs = nullptr;
    CUDA_CHECK(cudaMalloc(&device_costs, sizeof(host_costs)));
    CUDA_CHECK(cudaMemcpy(device_costs, host_costs, sizeof(host_costs), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    greedy_tile_schedule_kernel<<<1, 32>>>(device_costs, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    int load[3] = {};
    for (int i = 0; i < 8; ++i) {
        int w = host[i];
        verify::require(w >= 0 && w < 3);
        for (int j = 0; j < 3; ++j) verify::require(load[w] <= load[j]);
        load[w] += 8 - i;
    }
    verify::check_indices(3, [&](int i) { return host[8 + i] == load[i]; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_costs));
}
