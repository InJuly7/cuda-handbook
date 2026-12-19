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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void warp_linearization_kernel(int* out) {
    unsigned lane;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
    unsigned linear = threadIdx.x + blockDim.x * threadIdx.y;
    out[linear] = int(lane);
}
int main() {
    int host[64]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    warp_linearization_kernel<<<1, dim3(8, 8)>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i % 32; });
    check(cudaFree(device));
}
