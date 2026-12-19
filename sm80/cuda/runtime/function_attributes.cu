/* demo-meta
{
  "id": "sm80.cuda.runtime.function_attributes",
  "title": "Kernel function attributes",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaFuncGetAttributes",
    "cudaFuncSetAttribute"
  ],
  "variants": [],
  "knowledge_points": [
    "cudaFuncGetAttributes returns launch limits; cudaFuncSetAttribute configures dynamic shared memory."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.device_properties"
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

__global__ void function_attributes_kernel(int* out) {
    extern __shared__ int shared[];
    shared[threadIdx.x] = threadIdx.x + 1;
    out[threadIdx.x] = shared[threadIdx.x];
}

int main() {
    cudaFuncAttributes attr{};
    check(cudaFuncGetAttributes(&attr, function_attributes_kernel));
    verify::require(attr.maxThreadsPerBlock >= 32);
    check(cudaFuncSetAttribute(function_attributes_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024));
    check(cudaFuncGetAttributes(&attr, function_attributes_kernel));
    verify::require(attr.maxDynamicSharedSizeBytes >= 1024);
}
