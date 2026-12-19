/* demo-meta
{
  "id": "sm90.cuda.cluster.cluster_group",
  "title": "Thread block cluster",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "cluster",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "this_cluster",
    "cluster_group::block_rank",
    "cluster_group::sync",
    "cluster_group::map_shared_rank",
    "__cluster_dims__"
  ],
  "variants": [],
  "knowledge_points": [
    "Cluster group reports rank and enables access to another block's shared memory."
  ],
  "prerequisites": [
    "sm80.cuda.synchronization.syncthreads",
    "sm80.cuda.execution.grid_dim"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cooperative_groups.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

namespace cg = cooperative_groups;
__global__ void __cluster_dims__(2, 1, 1) cluster_group_kernel(int* out) {
    __shared__ int shared[32];
    auto cluster = cg::this_cluster();
    unsigned rank = cluster.block_rank();
    shared[threadIdx.x] = rank * 100 + threadIdx.x;
    cluster.sync();
    int* peer = cluster.map_shared_rank(shared, rank ^ 1);
    out[rank * 32 + threadIdx.x] = peer[threadIdx.x];
    cluster.sync();
}
int main() {
    int* device = nullptr;
    int host[64]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    cluster_group_kernel<<<2, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return ((i / 32) ^ 1) * 100 + i % 32; });
    CUDA_CHECK(cudaFree(device));
}
