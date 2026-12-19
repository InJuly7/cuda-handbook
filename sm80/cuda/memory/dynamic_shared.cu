/* demo-meta
{
  "id": "sm80.cuda.memory.dynamic_shared",
  "title": "Dynamic shared memory",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "extern __shared__"
  ],
  "variants": [],
  "knowledge_points": [
    "Launch third parameter specifies dynamic shared memory bytes."
  ],
  "prerequisites": [
    "sm80.cuda.memory.shared_memory"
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

__global__ void dynamic_shared_kernel(int* out) {
    extern __shared__ int s[];
    s[threadIdx.x] = threadIdx.x * 2;
    out[threadIdx.x] = s[threadIdx.x];
}

int main() {
    int* device = nullptr;
    int host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    dynamic_shared_kernel<<<1, 32, 32 * sizeof(int)>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i * 2; });
    check(cudaFree(device));
}
