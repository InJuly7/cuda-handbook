/* demo-meta
{
  "id": "sm80.cuda.runtime.malloc",
  "title": "Device allocation and free",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaMalloc",
    "cudaFree"
  ],
  "variants": [],
  "knowledge_points": [
    "cudaMalloc allocates device storage; cudaFree releases it."
  ],
  "prerequisites": [],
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

int main() {
    int* p = nullptr;
    // 分配 32 * sizeof(int) 字节未初始化的 device 内存, 并将地址写入 p.
    CUDA_CHECK(cudaMalloc(&p, 32 * sizeof(int)));
    verify::require(p != nullptr);
    CUDA_CHECK(cudaFree(p));
}
