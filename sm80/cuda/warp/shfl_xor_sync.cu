/* demo-meta
{
  "id": "sm80.cuda.warp.shfl_xor_sync",
  "title": "shfl xor sync",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "warp",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__shfl_xor_sync"
  ],
  "variants": [],
  "knowledge_points": [
    "XOR shuffle exchanges paired lane registers."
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

__global__ void shfl_xor_sync_kernel(const int* in, int* out) {
    // __shfl_xor_sync(mask, value, laneMask, width = warpSize)
    // mask 指定参与的 lane,
    // value 是当前 lane 提供的寄存器值.
    // laneMask 与当前 lane ID 做 XOR, 得到要读取的源 lane ID.
    // laneMask = 1 时, 0 <=> 1, 2 <=> 3, ..., 30 <=> 31.
    out[threadIdx.x] = __shfl_xor_sync(0xffffffff, in[threadIdx.x], 1);

    // Warp reduce 常写作 sum += __shfl_xor_sync(0xffffffff, sum, laneMask).
    // 第二个参数 sum 是当前 lane 的部分和, 第三个参数 laneMask 依次取 16, 8, 4, 2, 1.
    // laneMask = 16 的一轮会交换 lane 0 <=> 16, lane 1 <=> 17 等线程的部分和.
    // 经过 5 轮交换并累加后, 全部 32 个 lane 都得到完整的 warp 总和.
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

    shfl_xor_sync_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i ^ 1); });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
