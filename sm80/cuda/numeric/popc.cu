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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void popc_kernel(int* out) {
    unsigned mask = (1u << threadIdx.x) - 1u;
    // Population count 返回 mask 中置为 1 的 bit 数量.
    out[threadIdx.x] = __popc(mask);
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    popc_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i; });
    CUDA_CHECK(cudaFree(device));
}
