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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void managed_memory_kernel(int* values) { values[threadIdx.x] *= 2; }
int main() {
    int* values = nullptr;
    // host 和 device 都可以使用同一个指针访问 managed memory.
    CUDA_CHECK(cudaMallocManaged(&values, 32 * sizeof(int)));
    for (int i = 0; i < 32; ++i) values[i] = i;
    managed_memory_kernel<<<1, 32>>>(values);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    verify::generated(values, 32, [&](int i) { return 2 * i; });
    CUDA_CHECK(cudaFree(values));
}
