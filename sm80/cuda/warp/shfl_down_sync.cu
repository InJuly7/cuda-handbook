/* demo-meta
{
  "id": "sm80.cuda.warp.shfl_down_sync",
  "title": "shfl down sync",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "warp",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__shfl_down_sync"
  ],
  "variants": [],
  "knowledge_points": [
    "Down shuffle reads a later lane; the boundary lane retains its own value."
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

__global__ void shfl_down_sync_kernel(const int* in, int* out) {
    // __shfl_down_sync(mask, value, delta, width = warpSize)
    // mask 指定参与的 lane,
    // value 是当前 lane 提供的寄存器值,
    // delta 是相对 lane 偏移量.
    // delta = 1 时, lane 0 读取 lane 1, lane 1 读取 lane 2, lane 30 读取 lane 31.
    // lane 31 的源 lane 超出 width 范围, 返回自身的值.
    out[threadIdx.x] = __shfl_down_sync(0xffffffff, in[threadIdx.x], 1);

    // Warp reduce 常写作 sum += __shfl_down_sync(0xffffffff, sum, delta).
    // 第二个参数 sum 是当前 lane 的部分和, 第三个参数 delta 依次取 16, 8, 4, 2, 1.
    // 每轮将来自 lane + delta 的部分和累加到当前 lane, 最终 lane 0 得到完整的 warp 总和.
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

    shfl_down_sync_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i == 31 ? 31 : i + 1); });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
