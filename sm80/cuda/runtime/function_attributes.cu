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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void function_attributes_kernel(int* out) {
    extern __shared__ int shared[];
    shared[threadIdx.x] = threadIdx.x + 1;
    out[threadIdx.x] = shared[threadIdx.x];
}

int main() {
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, function_attributes_kernel));
    verify::require(attr.maxThreadsPerBlock >= 32);
    // 设置该 kernel 允许使用的最大 dynamic shared memory 字节数.
    CUDA_CHECK(cudaFuncSetAttribute(function_attributes_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024));
    CUDA_CHECK(cudaFuncGetAttributes(&attr, function_attributes_kernel));
    verify::require(attr.maxDynamicSharedSizeBytes >= 1024);
}
