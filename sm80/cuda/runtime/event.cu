/* demo-meta
{
  "id": "sm80.cuda.runtime.event",
  "title": "CUDA event timing",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaEventCreate",
    "cudaEventRecord",
    "cudaEventSynchronize",
    "cudaEventElapsedTime",
    "cudaEventDestroy"
  ],
  "variants": [],
  "knowledge_points": [
    "Events recorded in a stream establish ordering and report elapsed milliseconds."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.stream"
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
    cudaEvent_t start{}, end{};
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    check(cudaEventRecord(start));
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms = -1;
    check(cudaEventElapsedTime(&ms, start, end));
    verify::require(ms >= 0);
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}
