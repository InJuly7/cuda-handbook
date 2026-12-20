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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

int main() {
    int* device = nullptr;
    int* host = nullptr;
    cudaStream_t stream{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&host, sizeof(int)));
    // 创建 stream, 用于按顺序提交 device 操作.
    CUDA_CHECK(cudaStreamCreate(&stream));
    *host = -1;
    CUDA_CHECK(cudaMemsetAsync(device, 0, sizeof(int), stream));
    CUDA_CHECK(cudaMemcpyAsync(host, device, sizeof(int), cudaMemcpyDeviceToHost, stream));
    // 等待该 stream 中此前提交的所有操作完成.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    verify::require(*host == 0);
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFreeHost(host));
    CUDA_CHECK(cudaFree(device));
}
