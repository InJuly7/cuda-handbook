/* demo-meta
{
  "id": "sm80.cuda.memory.constant_memory",
  "title": "Constant memory",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__constant__",
    "cudaGetSymbolSize"
  ],
  "variants": [
    "cudaMemcpyToSymbol"
  ],
  "knowledge_points": [
    "A host symbol copy initializes a read-only device constant array; lanes may read the same or different positions."
  ],
  "prerequisites": [
    "sm80.cuda.memory.device_symbol"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    124,
    125,
    178,
    180,
    415,
    416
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

__constant__ int weights[4];
__global__ void constant_memory_kernel(int* out) { out[threadIdx.x] = weights[0] + weights[threadIdx.x % 4]; }
int main() {
    int values[4] = {3, 7, 11, 19}, host[32]{}, *p = nullptr;
    check(cudaMemcpyToSymbol(weights, values, sizeof(values)));
    size_t bytes = 0;
    check(cudaGetSymbolSize(&bytes, weights));
    verify::require(bytes == sizeof(values));
    check(cudaMalloc(&p, sizeof(host)));
    constant_memory_kernel<<<1, 32>>>(p);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return values[0] + values[i % 4]; });
    check(cudaFree(p));
}
