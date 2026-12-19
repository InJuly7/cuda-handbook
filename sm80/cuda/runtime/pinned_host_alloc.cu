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

int main() {
    int *host = nullptr, *device = nullptr;
    check(cudaHostAlloc(&host, 32 * sizeof(int), cudaHostAllocDefault));
    check(cudaMalloc(&device, 32 * sizeof(int)));
    cudaStream_t stream{};
    check(cudaStreamCreate(&stream));
    for (int i = 0; i < 32; ++i)
        host[i] = i + 1;
    check(cudaMemcpyAsync(device, host, 32 * sizeof(int), cudaMemcpyHostToDevice, stream));
    check(cudaStreamSynchronize(stream));
    for (int i = 0; i < 32; ++i)
        host[i] = 0;
    check(cudaMemcpyAsync(host, device, 32 * sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (int i = 0; i < 32; ++i)
        assert(host[i] == i + 1);
    check(cudaStreamDestroy(stream));
    check(cudaFree(device));
    check(cudaFreeHost(host));
}
