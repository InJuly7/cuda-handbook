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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

int main() {
    cudaGetLastError();
    cudaError_t error = cudaSetDevice(-1);
    verify::require(error == cudaErrorInvalidDevice);
    // cudaGetLastError 返回并清除调用它的 host 线程最近一次 runtime 错误.
    cudaError_t last = cudaGetLastError();
    verify::require(last == cudaErrorInvalidDevice);
    cudaError_t cleared = cudaGetLastError();
    verify::require(cleared == cudaSuccess);
}
