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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

int main() {
    int *device = nullptr, *host = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&host, sizeof(int)));
    cudaPointerAttributes d{}, h{};
    // 统一虚拟寻址使 runtime 能识别指针所属内存空间, cudaMemcpyDefault 据此推断拷贝方向.
    CUDA_CHECK(cudaPointerGetAttributes(&d, device));
    CUDA_CHECK(cudaPointerGetAttributes(&h, host));
    verify::require(d.type == cudaMemoryTypeDevice && h.type == cudaMemoryTypeHost);
    *host = 42;
    CUDA_CHECK(cudaMemcpy(device, host, sizeof(int), cudaMemcpyDefault));
    *host = 0;
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(int), cudaMemcpyDefault));
    verify::require(*host == 42);
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFreeHost(host));
}
