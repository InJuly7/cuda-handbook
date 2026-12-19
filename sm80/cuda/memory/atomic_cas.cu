/* demo-meta
{
  "id": "sm80.cuda.memory.atomic_cas",
  "title": "atomicCAS",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "atomicCAS"
  ],
  "variants": [],
  "knowledge_points": [
    "Atomic compare-and-swap changes the value only if it equals the expected value."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memset",
    "sm80.cuda.execution.thread_index"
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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void atomic_cas_kernel(int* out) { atomicCAS(out, 0, 7); }

int main() {
    int* device = nullptr;
    int host[1]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    atomic_cas_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 7);
    check(cudaFree(device));
}
