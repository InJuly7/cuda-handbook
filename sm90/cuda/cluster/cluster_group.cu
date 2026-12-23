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
// __cluster_dims__(2,1,1) 在编译时指定每个 cluster 包含两个 CTA (thread block).
// 两个 CTA 的 shared 各自独立, 但在同一 cluster 内可访问对方的 shared (distributed shared memory, DSM).
__global__ void __cluster_dims__(2, 1, 1) cluster_group_kernel(const int* in, int* out) {
    __shared__ int shared[32];
    // this_cluster() 获取当前 cluster 的 cooperative group, block_rank() 为 block 在该组内的编号 0 或 1.
    auto cluster = cg::this_cluster();
    unsigned rank = cluster.block_rank();
    shared[threadIdx.x] = in[rank * 32 + threadIdx.x];
    // rank0 的 shared=[0,1,...,31], rank1 的 shared=[100,101,...,131].
    // cluster.sync 等待两个 block 都初始化完 shared, 并保证它们已经开始执行, 可安全访问 DSM.
    cluster.sync();
    // map_shared_rank(local_ptr,rank) 保留本地 shared 的偏移, 将地址映射到目标 block 的 shared.
    // rank^1 翻转 rank 最低位: rank0 读 rank1, rank1 读 rank0, 每个线程读对方同下标元素.
    // out[0..31]=[100..131], out[32..63]=[0..31].
    int* peer = cluster.map_shared_rank(shared, rank ^ 1);
    out[rank * 32 + threadIdx.x] = peer[threadIdx.x];
    // 退出前再做一次 cluster.sync, 避免一个 block 先退出而另一个 block 仍在读取它的 shared.
    cluster.sync();
}
int main() {
    int* device = nullptr;
    int host[64]{};
    int host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i / 32 * 100 + i % 32;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    cluster_group_kernel<<<2, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return ((i / 32) ^ 1) * 100 + i % 32; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
