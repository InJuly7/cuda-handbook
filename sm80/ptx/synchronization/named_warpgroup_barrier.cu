/* demo-meta
{
  "id": "sm80.ptx.synchronization.named_warpgroup_barrier",
  "title": "Runtime named warpgroup barrier",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "barrier.cta.sync"
  ],
  "variants": [],
  "knowledge_points": [
    "Disjoint warpgroups synchronize their own 128 threads using different barrier ids."
  ],
  "prerequisites": [
    "sm80.ptx.synchronization.bar_sync"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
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

// barrier.cta.sync id,count: CTA 内命名 barrier ID 范围为 0~15, count 需为 warp 大小的倍数.
// "r" 允许运行时计算 barrier ID, "n" 将 count 编译为立即数, memory clobber 约束内存重排.
#define BAR_CTA_SYNC(id, count) asm volatile("barrier.cta.sync %0, %1;" ::"r"(id), "n"(count) : "memory")
__global__ void named_warpgroup_barrier_kernel(int* out) {
    __shared__ int values[256];
    int i = threadIdx.x;
    int group = i / 128;
    values[i] = i + 1;
    // 每组四个 warp 使用独立的 named CTA barrier, 只统计组内 128 个线程.
    // 线程 0~127 使用 ID=1, 128~255 使用 ID=2; 同一组各 lane 在同一个 barrier 汇合.
    BAR_CTA_SYNC(group + 1, 128);
    out[i] = values[group * 128 + (i + 33) % 128];
}
int main() {
    int host[256]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    named_warpgroup_barrier_kernel<<<1, 256>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i / 128 * 128 + (i + 33) % 128 + 1; });

    CUDA_CHECK(cudaFree(device));
}
