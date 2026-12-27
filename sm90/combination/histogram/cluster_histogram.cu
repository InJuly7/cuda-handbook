/* demo-meta
{
  "id": "sm90.combination.histogram.cluster_histogram",
  "title": "Distributed shared-memory histogram combine",
  "stage": "sm90",
  "kind": "combination",
  "topic": "histogram",
  "target": "sm_90",
  "learned": true,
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

// CUDA_CHECK(call): 检查 CUDA Runtime API 的调用结果.
// 执行 call 一次, 失败时打印文件名, 行号和错误信息并退出程序.
// call: 返回 cudaError_t 的 CUDA Runtime API 调用表达式.
#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#include <cooperative_groups.h>
__global__ void __cluster_dims__(2, 1, 1) cluster_histogram_kernel(const int* weights, int* out) {
    __shared__ int buffer[4];
    int lane = threadIdx.x;
    // 每个 CTA 的 T0~T3 各清零一个计数器.
    if (lane < 4) buffer[lane] = 0;
    __syncthreads();

    // 每个计数器由 8 个线程更新. 例如 T0, T4, ..., T28 更新 buffer[0].
    // CTA 0 每次加 1, 每项得到 8.
    // CTA 1 每次加 2, 每项得到 16.
    atomicAdd(&buffer[threadIdx.x % 4], weights[blockIdx.x]);

    auto cluster = cooperative_groups::this_cluster();
    // 两个 CTA 都完成累加后, 才能读取对方的 buffer.
    cluster.sync();
    if (lane < 4) {
        // T0~T3 分别读取本地和另一个 CTA 的 buffer[lane], 相加后写入 out.
        int* peer = cluster.map_shared_rank(buffer, 1 - cluster.block_rank());
        out[blockIdx.x * 4 + lane] = buffer[lane] + peer[lane];
    }
    // CTA 退出后, 它的共享内存 buffer 随之失效. 如果 CTA 0 提前退出, CTA 1 可能仍在通过 peer 读取它.
    // cluster.sync() 保证两个 CTA 都完成远端读取后才允许任一 CTA 退出.
    cluster.sync();
}

int main() {
    int *p = nullptr, host[8]{};
    const int host_weights[2] = {1, 2};
    int* device_weights = nullptr;
    CUDA_CHECK(cudaMalloc(&device_weights, sizeof(host_weights)));
    CUDA_CHECK(cudaMemcpy(device_weights, host_weights, sizeof(host_weights), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    cluster_histogram_kernel<<<2, 32>>>(device_weights, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 24);
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_weights));
}
