/* demo-meta
{
  "id": "sm80.combination.warp.warp_reduce",
  "title": "Warp shuffle reduction",
  "stage": "sm80",
  "kind": "combination",
  "topic": "warp",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "XOR shuffle tree sums one value from each lane; all 32 lanes receive the same sum."
  ],
  "prerequisites": [
    "sm80.cuda.warp.shfl_xor_sync"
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

__global__ void warp_reduce_kernel(const int* in, int* out) {
    int value = in[threadIdx.x];
    // 初始 value 为每个 lane 的输入值 1~32,
    // __shfl_xor_sync(0xffffffff, value, mask) 读取同伴的当前部分和.
    // 第一个参数 0xffffffff 是参与线程掩码,
    // 第三个参数 mask 是用于计算源 lane ID 的 XOR 掩码.
    // mask = 16: lane 0 <=> 16, lane 1 <=> 17 等, 每个 lane 累加 2 个输入值. lane 0 此时为 1 + 17 = 18.
    // mask = 8, 4, 2, 1: 依次合并此前互不重叠的部分和, 每轮覆盖的输入数量翻倍 (4, 8, 16, 32).
    // 五轮完成后所有 32 个 lane 均得到完整 warp 总和 1 + 2 + ... + 32 = 528.
    for (int mask = 16; mask > 0; mask /= 2) value += __shfl_xor_sync(0xffffffff, value, mask);
    out[threadIdx.x] = value;
}
int main() {
    int *device = nullptr, host[32]{};
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    warp_reduce_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 528);
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
