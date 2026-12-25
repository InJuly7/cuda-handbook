/* demo-meta
{
  "id": "sm90.cuda.runtime.cluster_launch_attribute",
  "title": "Runtime cluster launch attribute",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_90",
  "learned": true,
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
    // 每个 block 的 T0 写入当前 block 在其 cluster 内的局部 rank; blockIdx.x 则是全 grid 的 block 编号.
    if (threadIdx.x == 0) out[blockIdx.x] = cooperative_groups::this_cluster().block_rank();
}
int main() {
    int *p = nullptr, host[4]{};
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    cudaLaunchAttribute a{};
    // cudaLaunchAttributeClusterDimension 在 host 启动时指定 cluster 的 block 数量, 设为 (2,1,1) 时每个 cluster 有 2 个 CTA.
    a.id = cudaLaunchAttributeClusterDimension;
    a.val.clusterDim.x = 2;
    a.val.clusterDim.y = 1;
    a.val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg{};
    // gridDim 指定全 grid 的 CTA 总数 4, blockDim 指定每 CTA 32 线程.
    // cluster:      0       |    1
    // blockIdx.x:   0    1  |    2    3
    // block_rank:   0    1  |    0    1
    // cudaLaunchKernelEx 使用 cfg.attrs 指向包含 1 个元素的 launch 属性数组.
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
