/* demo-meta
{
  "id": "sm80.combination.reduction.two_shot_allreduce",
  "title": "Two-shot logical-rank allreduce",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Reduce-scatter assigns distinct result partitions to logical ranks; allgather reconstructs the same full vector for each rank."
  ],
  "prerequisites": [
    "sm80.combination.reduction.block_reduction"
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

__global__ void two_shot_allreduce_kernel(int* out) {
    __shared__ int reduced[16];
    int i = threadIdx.x;
    if (i < 16) {
        int s = 0;
        for (int rank = 0; rank < 2; ++rank) s += rank * 10 + i;
        reduced[i] = s;
    }
    __syncwarp();
    out[i] = reduced[i % 16];
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    two_shot_allreduce_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return 2 * (i % 16) + 10; });

    CUDA_CHECK(cudaFree(device));
}
