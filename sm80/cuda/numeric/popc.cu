/* demo-meta
{
  "id": "sm80.cuda.numeric.popc",
  "title": "Population count",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__popc"
  ],
  "variants": [],
  "knowledge_points": [
    "Population count returns the number of set bits; the mask derived from the lane contains exactly lane low bits."
  ],
  "prerequisites": [
    "sm80.cuda.warp.ballot_sync"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ],
  "pmpp_pdf_pages": [
    493,
    495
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

__global__ void popc_kernel(int* out) {
    unsigned mask = (1u << threadIdx.x) - 1u;
    out[threadIdx.x] = __popc(mask);
}
int main() {
    int host[32]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    popc_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i; });
    check(cudaFree(device));
}
