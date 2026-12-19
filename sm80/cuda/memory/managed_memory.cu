/* demo-meta
{
  "id": "sm80.cuda.memory.managed_memory",
  "title": "Managed memory",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaMallocManaged"
  ],
  "variants": [],
  "knowledge_points": [
    "CPU and GPU access the same allocation with one pointer; device synchronization is required before CPU consumes the output."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.unified_addressing",
    "sm80.cuda.runtime.device_synchronize"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    508,
    509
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

__global__ void managed_memory_kernel(int* values) { values[threadIdx.x] *= 2; }
int main() {
    int* values = nullptr;
    check(cudaMallocManaged(&values, 32 * sizeof(int)));
    for (int i = 0; i < 32; ++i) values[i] = i;
    managed_memory_kernel<<<1, 32>>>(values);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    verify::generated(values, 32, [&](int i) { return 2 * i; });
    check(cudaFree(values));
}
