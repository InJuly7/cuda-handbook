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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void laneid_kernel(unsigned* out) {
    unsigned lane;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
    out[threadIdx.x] = lane;
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    laneid_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return unsigned(i); });
    check(cudaFree(device));
}
