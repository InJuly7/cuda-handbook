/* demo-meta
{
  "id": "sm80.cuda.memory.shared_memory",
  "title": "Shared memory",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__shared__"
  ],
  "variants": [],
  "knowledge_points": [
    "Each block has its own shared array; each lane reads its initialized element."
  ],
  "prerequisites": [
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

__global__ void shared_memory_kernel(int* out) {
    __shared__ int s[32];
    s[threadIdx.x] = threadIdx.x + 3;
    out[blockIdx.x * 32 + threadIdx.x] = s[threadIdx.x];
}

int main() {
    int* device = nullptr;
    int host[64]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    shared_memory_kernel<<<2, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i % 32 + 3; });
    check(cudaFree(device));
}
