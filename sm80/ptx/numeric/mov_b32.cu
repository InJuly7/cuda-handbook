/* demo-meta
{
  "id": "sm80.ptx.numeric.mov_b32",
  "title": "Bitwise register move",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "mov.b32"
  ],
  "variants": [],
  "knowledge_points": [
    "mov.b32 preserves an exact bit pattern."
  ],
  "prerequisites": [
    "sm80.ptx.execution.laneid"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ]
}
*/

#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}


__global__ void demo(unsigned* out) {
    unsigned value;
    asm volatile("mov.b32 %0, %1;" : "=r"(value) : "r"(0x3f800000u));
    out[threadIdx.x] = value;
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i) {
        assert(host[i] == 0x3f800000u);
    }
    check(cudaFree(device));
}
