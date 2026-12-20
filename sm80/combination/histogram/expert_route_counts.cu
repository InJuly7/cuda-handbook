/* demo-meta
{
  "id": "sm80.combination.histogram.expert_route_counts",
  "title": "Shared expert histogram",
  "stage": "sm80",
  "kind": "combination",
  "topic": "histogram",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Top-k expert assignments are counted in shared memory before writing contiguous expert counts."
  ],
  "prerequisites": [
    "sm80.combination.histogram.histogram_private"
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

__global__ void expert_route_counts_kernel(int* out) {
    __shared__ int counts[4];
    int lane = threadIdx.x;
    if (lane < 4) counts[lane] = 0;
    __syncwarp();
    // 在 shared memory 的 expert 计数器中统计每个 token 的两次路由.
    atomicAdd(&counts[(lane * 3) % 4], 1);
    atomicAdd(&counts[(lane + 1) % 4], 1);
    __syncwarp();
    if (lane < 4) out[lane] = counts[lane];
}
int main() {
    int host[4]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    expert_route_counts_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 16);

    CUDA_CHECK(cudaFree(device));
}
