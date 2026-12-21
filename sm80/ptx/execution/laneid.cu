/* demo-meta
{
  "id": "sm80.ptx.execution.laneid",
  "title": "PTX lane index",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "mov",
    "%laneid"
  ],
  "variants": [
    "mov.u32"
  ],
  "knowledge_points": [
    "The laneid special register identifies each lane within a warp; two warps in the same 64-thread block each report lane IDs 0 through 31."
  ],
  "prerequisites": [
    "sm80.cuda.execution.warp_size"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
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

// 读取 PTX 特殊寄存器 %laneid, 得到当前 warp 内的硬件 lane 编号.
// 一维 block 中等价于 threadIdx.x % warpSize.
#define MOV_LANEID(lane) asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane))

__global__ void laneid_kernel(unsigned* out) {
    unsigned lane;
    // T0~T31 属于第一个 warp, T32~T63 属于第二个 warp, 两者的 lane ID 均为 0~31.
    MOV_LANEID(lane);
    out[threadIdx.x] = lane;
}

int main() {
    unsigned* device = nullptr;
    unsigned host[64]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    // 一个 block 启动 64 个线程, 包含两个 warp.
    laneid_kernel<<<1, 64>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return unsigned(i % 32); });
    CUDA_CHECK(cudaFree(device));
}
