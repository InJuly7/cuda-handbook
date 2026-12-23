/* demo-meta
{
  "id": "sm80.cuda.warp.shfl_up_sync",
  "title": "shfl up sync",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "warp",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__shfl_up_sync"
  ],
  "variants": [],
  "knowledge_points": [
    "Up shuffle reads an earlier lane; the boundary lane retains its own value."
  ],
  "prerequisites": [
    "sm80.cuda.warp.active_mask"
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void shfl_up_sync_kernel(const int* in, int* out) {
    // __shfl_up_sync(mask, value, delta, width = warpSize)
    // mask 指定参与的 lane, 0xffffffff 表示全部 32 个 lane.
    // value 是当前 lane 提供的寄存器值.
    // delta 是相对 lane 偏移量, 源 lane ID = 当前 lane ID - delta.
    // width 默认 32, 可用 2 的幂将 warp 划分为独立的子组.
    // delta = 1 时, lane 1 读取 lane 0, lane 2 读取 lane 1, lane 31 读取 lane 30.
    // lane 0 的源 lane 超出 width 范围, 返回自身的值.
    out[threadIdx.x] = __shfl_up_sync(0xffffffff, in[threadIdx.x], 1);

    // Warp scan (前缀和) 常用 __shfl_up_sync, delta 依次取 1, 2, 4, 8, 16.
    // 每轮先由所有 lane 交换当前部分和, 再由 lane ID >= delta 的线程执行累加.
}

int main() {
    int* device = nullptr;
    int host[32]{};
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    shfl_up_sync_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i == 0 ? 0 : i - 1); });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
