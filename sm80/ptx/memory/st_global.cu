/* demo-meta
{
  "id": "sm80.ptx.memory.st_global",
  "title": "Global store",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "st.global"
  ],
  "variants": [
    "st.global.u32"
  ],
  "knowledge_points": [
    "st.global writes to an address in global memory."
  ],
  "prerequisites": [
    "sm80.ptx.memory.ld_global"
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

__global__ void st_global_kernel(unsigned* out) {
    unsigned value = threadIdx.x + 1;
    asm volatile("st.global.u32 [%0], %1;" ::"l"(out + threadIdx.x), "r"(value) : "memory");
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    st_global_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return unsigned(i + 1); });
    check(cudaFree(device));
}
