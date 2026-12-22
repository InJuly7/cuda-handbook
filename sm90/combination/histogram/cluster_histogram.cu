/* demo-meta
{
  "id": "sm90.combination.histogram.cluster_histogram",
  "title": "Distributed shared-memory histogram combine",
  "stage": "sm90",
  "kind": "combination",
  "topic": "histogram",
  "target": "sm_90",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each CTA makes a local histogram and the cluster reads the peer bins before either CTA exits."
  ],
  "prerequisites": [
    "sm90.cuda.cluster.cluster_group",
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

#include <cooperative_groups.h>
__global__ void __cluster_dims__(2, 1, 1) cluster_histogram_kernel(int* out) {
    __shared__ int bins[4];
    int lane = threadIdx.x;
    if (lane < 4) bins[lane] = 0;
    __syncthreads();
    // 各 CTA 先在本地 shared 形成 4 个 histogram bin, 每 bin 接收 8 个 lane 的增量.
    atomicAdd(&bins[(lane + blockIdx.x) % 4], blockIdx.x + 1);
    __syncthreads();
    auto cluster = cooperative_groups::this_cluster();
    cluster.sync();
    if (lane < 4) {
        // cluster.sync 后可访问其他 CTA 的 DSM bins, rank0 的每 bin=8, rank1=16, 合并为 24.
        // 最后的 cluster.sync 保证 peer shared 仍存活直到读操作完成.
        int* peer = cluster.map_shared_rank(bins, 1 - cluster.block_rank());
        out[blockIdx.x * 4 + lane] = bins[lane] + peer[lane];
    }
    cluster.sync();
}
int main() {
    int *p = nullptr, host[8]{};
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    cluster_histogram_kernel<<<2, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 24);
    CUDA_CHECK(cudaFree(p));
}
