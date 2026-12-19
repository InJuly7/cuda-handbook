/* demo-meta
{
  "id": "sm80.cuda.runtime.memcpy",
  "title": "Host and device copies",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaMemcpy"
  ],
  "variants": [
    "cudaMemcpyHostToDevice",
    "cudaMemcpyDeviceToHost"
  ],
  "knowledge_points": [
    "cudaMemcpy transfers bytes in both directions, preserving values."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.malloc"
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
    int source[4] = {3, 5, 7, 9}, result[4]{};
    int* p = nullptr;
    check(cudaMalloc(&p, sizeof(source)));
    check(cudaMemcpy(p, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemcpy(result, p, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, source);
    check(cudaFree(p));
}
