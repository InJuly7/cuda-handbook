/* demo-meta
{
  "id": "sm80.cuda.runtime.stream",
  "title": "Stream lifecycle and synchronization",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaStreamCreate",
    "cudaStreamSynchronize",
    "cudaStreamDestroy",
    "cudaMemsetAsync",
    "cudaMemcpyAsync",
    "cudaMallocHost",
    "cudaFreeHost"
  ],
  "variants": [],
  "knowledge_points": [
    "Operations enqueued to a stream complete before cudaStreamSynchronize returns."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memset"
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

int main() {
    int* device = nullptr;
    int* host = nullptr;
    cudaStream_t stream{};
    check(cudaMalloc(&device, sizeof(int)));
    check(cudaMallocHost(&host, sizeof(int)));
    check(cudaStreamCreate(&stream));
    *host = -1;
    check(cudaMemsetAsync(device, 0, sizeof(int), stream));
    check(cudaMemcpyAsync(host, device, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    verify::require(*host == 0);
    check(cudaStreamDestroy(stream));
    check(cudaFreeHost(host));
    check(cudaFree(device));
}
