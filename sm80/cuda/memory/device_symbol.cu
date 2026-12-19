/* demo-meta
{
  "id": "sm80.cuda.memory.device_symbol",
  "title": "Device global symbol",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__device__ variable",
    "cudaMemcpyToSymbol",
    "cudaMemcpyFromSymbol"
  ],
  "variants": [],
  "knowledge_points": [
    "A device-scope symbol is shared across kernel launches and can be updated and read through the symbol copy APIs."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add",
    "sm80.cuda.runtime.memcpy"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    124,
    125
  ]
}
*/

#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__device__ int device_counter;
__global__ void increment() {
    atomicAdd(&device_counter, 1);
}
int main() {
    int initial = 7, result = 0;
    check(cudaMemcpyToSymbol(device_counter, &initial, sizeof(initial)));
    increment<<<1, 32>>>();
    check(cudaGetLastError());
    increment<<<1, 32>>>();
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpyFromSymbol(&result, device_counter, sizeof(result)));
    assert(result == 71);
}
