/* demo-meta
{
  "id": "sm80.cuda.runtime.pinned_host_alloc",
  "title": "Page-locked host allocation",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaHostAlloc"
  ],
  "variants": [
    "cudaHostAllocDefault",
    "cudaFreeHost"
  ],
  "knowledge_points": [
    "cudaHostAlloc allocates page-locked host storage for asynchronous transfers; cudaFreeHost releases it."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.stream"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    469,
    472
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
    int *host = nullptr, *device = nullptr;
    // 分配 page-locked host 内存, 可用于异步 DMA 传输.
    CUDA_CHECK(cudaHostAlloc(&host, 32 * sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&device, 32 * sizeof(int)));
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));
    for (int i = 0; i < 32; ++i) host[i] = i + 1;
    CUDA_CHECK(cudaMemcpyAsync(device, host, 32 * sizeof(int), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < 32; ++i) host[i] = 0;
    CUDA_CHECK(cudaMemcpyAsync(host, device, 32 * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    verify::generated(host, 32, [&](int i) { return i + 1; });
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFreeHost(host));
}
