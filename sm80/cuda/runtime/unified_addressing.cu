/* demo-meta
{
  "id": "sm80.cuda.runtime.unified_addressing",
  "title": "Unified virtual addresses",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaPointerGetAttributes",
    "cudaMemcpyDefault"
  ],
  "variants": [],
  "knowledge_points": [
    "cudaPointerGetAttributes classifies allocated device and host pointers; cudaMemcpyDefault infers the transfer direction."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memcpy",
    "sm80.cuda.runtime.pinned_host_alloc"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    506,
    508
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
    int *device = nullptr, *host = nullptr;
    check(cudaMalloc(&device, sizeof(int)));
    check(cudaMallocHost(&host, sizeof(int)));
    cudaPointerAttributes d{}, h{};
    check(cudaPointerGetAttributes(&d, device));
    check(cudaPointerGetAttributes(&h, host));
    verify::require(d.type == cudaMemoryTypeDevice && h.type == cudaMemoryTypeHost);
    *host = 42;
    check(cudaMemcpy(device, host, sizeof(int), cudaMemcpyDefault));
    *host = 0;
    check(cudaMemcpy(host, device, sizeof(int), cudaMemcpyDefault));
    verify::require(*host == 42);
    check(cudaFree(device));
    check(cudaFreeHost(host));
}
