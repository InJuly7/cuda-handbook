/* demo-meta
{
  "id": "sm80.cuda.runtime.device_synchronize",
  "title": "Device synchronization",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaDeviceSynchronize"
  ],
  "variants": [],
  "knowledge_points": [
    "cudaDeviceSynchronize waits for previously submitted device work and reports asynchronous failures."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memcpy",
    "sm80.cuda.runtime.last_error"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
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

__global__ void device_synchronize_kernel(int* p) { *p = 42; }

int main() {
    int* p = nullptr;
    check(cudaMalloc(&p, sizeof(int)));
    device_synchronize_kernel<<<1, 1>>>(p);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    int value = 0;
    check(cudaMemcpy(&value, p, sizeof(int), cudaMemcpyDeviceToHost));
    verify::require(value == 42);
    check(cudaFree(p));
}
