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

__global__ void two_shot_allreduce_kernel(const int* in, int* out) {
    __shared__ int reduced[16];
    int i = threadIdx.x;
    // 模拟 reduce-scatter: 每个输出位置累加对应的 rank 贡献.
    if (i < 16) {
        int s = 0;
        for (int rank = 0; rank < 2; ++rank) s += in[rank * 16 + i];
        reduced[i] = s;
    }
    __syncwarp();
    // 模拟 allgather: 每个逻辑 rank 取得完整的归约结果.
    out[i] = reduced[i % 16];
}
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i / 16 * 10 + i % 16;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    two_shot_allreduce_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return 2 * (i % 16) + 10; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
