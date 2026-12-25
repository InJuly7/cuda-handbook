/* demo-meta
{
  "id": "sm90.cuda.cluster.cluster_group",
  "title": "Thread block cluster",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "cluster",
  "target": "sm_90",
  "learned": true,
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
// 指定一个 cluster 在三个方向上各有多少个 block
// __cluster_dims__(2,1,1) 在编译时指定每个 cluster 在 x 方向包含两个 CTA (thread block).
// 两个 CTA 的 shared 各自独立, 但在同一 cluster 内可访问对方的 shared (distributed shared memory, DSM).
__global__ void __cluster_dims__(2, 1, 1) cluster_group_kernel(const int* in, int* out) {
    __shared__ int shared[32];
    // Cooperative Groups 可以按不同粒度把线程分组, 例如一个 warp 内的 16 个线程,
    // 一个 block 的全部线程, 甚至同一个 cluster 内多个 block 的全部线程.
    auto cluster = cg::this_cluster();
    // block_rank() 返回当前 block 在 cluster 内的编号 0 或 1.
    unsigned rank = cluster.block_rank();
    shared[threadIdx.x] = in[rank * 32 + threadIdx.x];
    // rank0 的 shared=[0,1,...,31],
    // rank1 的 shared=[100,101,...,131].
    // group.sync() 时先确认 group 包含哪些线程. 组内所有线程都要到达同步点才能继续.
    // this_cluster() 包含 2 个 block, 每个 block 有 32 个线程, 共 64 个线程.
    // cluster.sync() 同步两个 block 的全部 64 个线程, 确保双方都初始化完 shared 后再读取对方的数据.
    cluster.sync();
    // map_shared_rank(local_ptr,rank) 保留源 block 共享内存中的偏移, 将地址映射到目标 block 的 shared.
    // rank 是当前 block 在 cluster 内的编号. rank ^ 1 算出对方的编号: 0 -> 1, 1 -> 0.
    // shared 指向调用线程所在 block 的 shared[0]. 返回的新指针 peer 指向对方 block 的共享内存中的 shared[0].
    // 例如 rank 0 的线程 5 读 peer[5] 得到 rank 1 的 105, rank 1 的线程 5 读 peer[5] 得到 rank 0 的 5.
    // out[0..31]=[100..131],
    // out[32..63]=[0..31].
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
