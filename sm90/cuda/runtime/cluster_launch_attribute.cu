/* demo-meta
{
  "id": "sm90.cuda.runtime.cluster_launch_attribute",
  "title": "Runtime cluster launch attribute",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "cudaLaunchAttributeClusterDimension"
  ],
  "variants": [],
  "knowledge_points": [
    "cudaLaunchKernelEx specifies a two-CTA cluster at runtime; each CTA observes its cluster-relative rank."
  ],
  "prerequisites": [
    "sm90.cuda.runtime.programmatic_launch",
    "sm90.cuda.cluster.cluster_group"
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
__global__ void cluster_launch_attribute_kernel(int* out) {
    if (threadIdx.x == 0) out[blockIdx.x] = cooperative_groups::this_cluster().block_rank();
}
int main() {
    int *p = nullptr, host[4]{};
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    cudaLaunchAttribute a{};
    // cudaLaunchAttributeClusterDimension 在 runtime 指定 cluster 形状, 可与 cudaLaunchKernelEx 配合.
    a.id = cudaLaunchAttributeClusterDimension;
    a.val.clusterDim.x = 2;
    a.val.clusterDim.y = 1;
    a.val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg{};
    // grid 仍按 CTA 数指定, 4 个 CTA 按每 cluster 2 个组成 2 个 cluster, rank 分别为 0,1,0,1.
    cfg.gridDim = dim3(4);
    cfg.blockDim = dim3(32);
    cfg.attrs = &a;
    cfg.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, cluster_launch_attribute_kernel, p));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i % 2; });
    CUDA_CHECK(cudaFree(p));
}
