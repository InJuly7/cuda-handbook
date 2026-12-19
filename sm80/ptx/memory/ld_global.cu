/* demo-meta
{
  "id": "sm80.ptx.memory.ld_global",
  "title": "Global load",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "ld.global"
  ],
  "variants": [
    "ld.global.u32"
  ],
  "knowledge_points": [
    "ld.global reads aligned global memory by its 64-bit address."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memcpy"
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
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(value) : "l"(out) : "memory");
    out[threadIdx.x + 1] = value;
}

int main() {
    unsigned* device = nullptr;
    unsigned host[33]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    unsigned input = 7;
    check(cudaMemcpy(device, &input, sizeof(input), cudaMemcpyHostToDevice));
    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 33; ++i) {
        assert(host[i] == (i == 0 ? 7u : 7u));
    }
    check(cudaFree(device));
}
