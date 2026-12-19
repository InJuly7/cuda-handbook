/* demo-meta
{
  "id": "sm80.cuda.runtime.occupancy",
  "title": "Active blocks per multiprocessor",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaOccupancyMaxActiveBlocksPerMultiprocessor"
  ],
  "variants": [],
  "knowledge_points": [
    "Occupancy API reports a positive bound for a valid block size."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.function_attributes"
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

__global__ void occupancy_kernel(int* p) { p[threadIdx.x] = threadIdx.x; }

int main() {
    int blocks = 0, device = 0, limit = 0;
    check(cudaGetDevice(&device));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, occupancy_kernel, 32, 0));
    check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxBlocksPerMultiprocessor, device));
    verify::require(blocks > 0 && blocks <= limit);
}
