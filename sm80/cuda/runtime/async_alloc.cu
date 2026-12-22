/* demo-meta
{
  "id": "sm80.cuda.runtime.async_alloc",
  "title": "Stream-ordered allocation",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaMallocAsync",
    "cudaFreeAsync"
  ],
  "variants": [],
  "knowledge_points": [
    "Allocation, use, and deallocation are ordered in a single stream."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.stream"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void async_alloc_kernel(int* p) { p[threadIdx.x] = 2 * threadIdx.x; }
int main() {
    cudaStream_t stream;
    int *device = nullptr, host[32]{};
    CUDA_CHECK(cudaStreamCreate(&stream));
    // 分配操作在 stream 中有序执行, 同一 stream 的后续任务可以使用返回的指针.
    // cudaMallocAsync(&ptr, size, stream) 将内存池的分配排入 stream, 返回后可用指针提交有序的后续操作.
    CUDA_CHECK(cudaMallocAsync(&device, sizeof(host), stream));
    async_alloc_kernel<<<1, 32, 0, stream>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(host, device, sizeof(host), cudaMemcpyDeviceToHost, stream));
    // 在 kernel 最后一次使用该内存之后, 将释放操作加入 stream.
    // cudaFreeAsync(ptr, stream) 将释放排入 stream; 本例在 kernel 和 D2H copy 之后释放, 同步后才访问 host 结果.
    CUDA_CHECK(cudaFreeAsync(device, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    verify::generated(host, [](int i) { return 2 * i; });
}
