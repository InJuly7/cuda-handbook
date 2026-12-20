/* demo-meta
{
  "id": "sm80.ptx.execution.laneid",
  "title": "PTX lane index",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "mov",
    "%laneid"
  ],
  "variants": [
    "mov.u32"
  ],
  "knowledge_points": [
    "The laneid special register identifies each lane within a warp."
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

#define MOV_LANEID(lane) asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane))

__global__ void laneid_kernel(unsigned* out) {
    unsigned lane;
    // 读取 PTX 特殊寄存器 %laneid, 得到当前 warp 内的硬件 lane 编号.
    MOV_LANEID(lane);
    out[threadIdx.x] = lane;
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    laneid_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return unsigned(i); });
    CUDA_CHECK(cudaFree(device));
}
