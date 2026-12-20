/* demo-meta
{
  "id": "sm80.cuda.memory.managed_symbol",
  "title": "Managed global symbol",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__managed__"
  ],
  "variants": [],
  "knowledge_points": [
    "A __managed__ variable can be named on host and device, with synchronization before the host reads device writes."
  ],
  "prerequisites": [
    "sm80.cuda.memory.managed_memory",
    "sm80.cuda.memory.device_symbol"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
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

// host 和 device 代码都可以直接使用 managed symbol 的变量名访问它.
__managed__ int value;
__global__ void managed_symbol_kernel() { atomicAdd(&value, 1); }
int main() {
    value = 3;
    managed_symbol_kernel<<<1, 32>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    verify::require(value == 35);
}
