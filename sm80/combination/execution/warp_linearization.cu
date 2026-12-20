/* demo-meta
{
  "id": "sm80.combination.execution.warp_linearization",
  "title": "Linearization of multidimensional lanes",
  "stage": "sm80",
  "kind": "combination",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Lane number follows the x-fastest linear thread index modulo warp size even when the block is two-dimensional."
  ],
  "prerequisites": [
    "sm80.cuda.execution.dim3",
    "sm80.ptx.execution.laneid"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    97,
    100
  ],
  "warp_reason": "Two warps show linear mapping."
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

__global__ void warp_linearization_kernel(int* out) {
    unsigned lane;
    MOV_LANEID(lane);
    // 按 x 维变化最快的方式展开线程坐标, laneid 等于线性索引模 32.
    unsigned linear = threadIdx.x + blockDim.x * threadIdx.y;
    out[linear] = int(lane);
}
int main() {
    int host[64]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    warp_linearization_kernel<<<1, dim3(8, 8)>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i % 32; });
    CUDA_CHECK(cudaFree(device));
}
