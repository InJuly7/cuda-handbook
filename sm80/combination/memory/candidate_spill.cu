/* demo-meta
{
  "id": "sm80.combination.memory.candidate_spill",
  "title": "Shared candidate buffer with global overflow",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "The first bounded set of candidates remains shared; extra candidates spill to a global slice without loss."
  ],
  "prerequisites": [
    "sm80.combination.graph.bfs_private_frontier",
    "sm80.combination.sorting.topk_equal_ties"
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

__global__ void candidate_spill_kernel(const int* in, int* out) {
    __shared__ int count, local[8];
    int i = threadIdx.x;
    if (i == 0) count = 0;
    __syncwarp();
    if (in[i]) {
        int pos = atomicAdd(&count, 1);
        // 前 8 个候选保留在 shared memory 中, 其余候选溢出到全局输出.
        if (pos < 8)
            local[pos] = i;
        else
            out[pos] = i;
    }
    __syncwarp();
    if (i < 8) out[i] = local[i];
}
int main() {
    int host[16]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i % 2 == 0;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    candidate_spill_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    int seen[32]{};
    for (int i = 0; i < 16; ++i) {
        verify::require(host[i] >= 0 && host[i] < 32 && host[i] % 2 == 0);
        ++seen[host[i]];
    }
    verify::generated(seen, [](int i) { return 1 - i % 2; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
