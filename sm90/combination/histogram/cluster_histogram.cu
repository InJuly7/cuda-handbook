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
__global__ void __cluster_dims__(2, 1, 1) cluster_histogram_kernel(const int* bins_in, const int* weights, int* out) {
    __shared__ int bins[4];
    int lane = threadIdx.x;
    if (lane < 4) bins[lane] = 0;
    // 每个 block 的 T0..T3 初始化 4 个本地 bin, CTA 同步后所有线程才能更新它们.
    __syncthreads();
    // 每个 CTA 按 (lane+blockIdx.x)%4 选择 4 个 bin, 每个 bin 恰有 8 个 lane 命中.
    // CTA0 每线程加 1: bins=[8,8,8,8]; CTA1 每线程加 2: bins=[16,16,16,16].
    // atomicAdd 保证并发更新同一个 bin 时所有增量都被统计.
    atomicAdd(&bins[bins_in[blockIdx.x * 32 + lane]], weights[blockIdx.x]);
    __syncthreads();
    auto cluster = cooperative_groups::this_cluster();
    // 本地 CTA 同步只等待本 block, cluster.sync 等待两个 block 均完成 histogram 后可读对方的 DSM.
    cluster.sync();
    if (lane < 4) {
        // 当前 block 和 peer 分别贡献本地 4 个 bin, T0..T3 各负责一个 bin 合并.
        // rank0 输出 [8+16,...]=[24,24,24,24], rank1 同样输出 [16+8,...].
        int* peer = cluster.map_shared_rank(bins, 1 - cluster.block_rank());
        out[blockIdx.x * 4 + lane] = bins[lane] + peer[lane];
    }
    // 两个 CTA 都读完远端 shared 后才允许退出, 保证 DSM 的存储仍然有效.
    cluster.sync();
}
int main() {
    int *p = nullptr, host[8]{};
    int host_bins_in[64];
    for (int i = 0; i < 64; ++i) host_bins_in[i] = (i % 32 + i / 32) % 4;
    int* device_bins_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_bins_in, sizeof(host_bins_in)));
    CUDA_CHECK(cudaMemcpy(device_bins_in, host_bins_in, sizeof(host_bins_in), cudaMemcpyHostToDevice));
    int host_weights[2];
    for (int i = 0; i < 2; ++i) host_weights[i] = i + 1;
    int* device_weights = nullptr;
    CUDA_CHECK(cudaMalloc(&device_weights, sizeof(host_weights)));
    CUDA_CHECK(cudaMemcpy(device_weights, host_weights, sizeof(host_weights), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    cluster_histogram_kernel<<<2, 32>>>(device_bins_in, device_weights, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 24);
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_bins_in));
    CUDA_CHECK(cudaFree(device_weights));
}
