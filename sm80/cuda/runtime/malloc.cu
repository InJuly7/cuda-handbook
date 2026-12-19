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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    int* p = nullptr;
    check(cudaMalloc(&p, 32 * sizeof(int)));
    verify::require(p != nullptr);
    check(cudaFree(p));
}
