/* demo-meta
{
  "id": "sm80.cuda.runtime.memset",
  "title": "Byte initialization",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaMemset"
  ],
  "variants": [],
  "knowledge_points": [
    "cudaMemset repeats one byte, not an integer value."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memcpy"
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
    unsigned* p = nullptr;
    unsigned value = 0;
    check(cudaMalloc(&p, sizeof(value)));
    check(cudaMemset(p, 0x12, sizeof(value)));
    check(cudaMemcpy(&value, p, sizeof(value), cudaMemcpyDeviceToHost));
    verify::require(value == 0x12121212u);
    check(cudaFree(p));
}
