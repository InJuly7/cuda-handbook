/* demo-meta
{
  "id": "sm80.cuda.runtime.get_device",
  "title": "Device selection",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaGetDeviceCount",
    "cudaSetDevice",
    "cudaGetDevice"
  ],
  "variants": [],
  "knowledge_points": [
    "cudaSetDevice changes the current device; cudaGetDevice retrieves it."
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
    int count = 0, device = -1;
    check(cudaGetDeviceCount(&count));
    verify::require(count > 0);
    check(cudaSetDevice(0));
    check(cudaGetDevice(&device));
    verify::require(device == 0);
}
