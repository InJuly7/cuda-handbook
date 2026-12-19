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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#include <cooperative_groups.h>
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
    check(cudaMalloc(&device, sizeof(host)));
    cluster_group_kernel<<<2, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return ((i / 32) ^ 1) * 100 + i % 32; });
    check(cudaFree(device));
}
