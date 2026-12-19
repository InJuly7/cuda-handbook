/* demo-meta
{
  "id": "sm80.ptx.memory.ld_shared",
  "title": "Shared load",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "ld.shared"
  ],
  "variants": [
    "ld.shared.u32"
  ],
  "knowledge_points": [
    "ld.shared accesses a shared-memory byte address."
  ],
  "prerequisites": [
    "sm80.cuda.memory.cvta_generic_to_shared",
    "sm80.cuda.synchronization.syncwarp"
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

__global__ void ld_shared_kernel(unsigned* out) {
    __shared__ unsigned data[32];
    data[threadIdx.x] = threadIdx.x + 1;
    __syncwarp();
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(data + threadIdx.x));
    unsigned value;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(value) : "r"(address) : "memory");
    out[threadIdx.x] = value;
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    ld_shared_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return unsigned(i + 1); });
    check(cudaFree(device));
}
