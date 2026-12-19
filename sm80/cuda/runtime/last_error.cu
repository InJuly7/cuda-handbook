/* demo-meta
{
  "id": "sm80.cuda.runtime.last_error",
  "title": "Runtime error state",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaGetLastError",
    "cudaGetErrorString"
  ],
  "variants": [],
  "knowledge_points": [
    "cudaGetLastError returns and clears the per-thread last error state."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.get_device"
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

int main() {
    cudaGetLastError();
    cudaError_t error = cudaSetDevice(-1);
    verify::require(error == cudaErrorInvalidDevice);
    cudaError_t last = cudaGetLastError();
    verify::require(last == cudaErrorInvalidDevice);
    cudaError_t cleared = cudaGetLastError();
    verify::require(cleared == cudaSuccess);
}
