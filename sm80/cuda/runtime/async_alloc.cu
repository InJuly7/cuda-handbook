/* demo-meta
{
  "id": "sm80.cuda.runtime.async_alloc",
  "title": "Stream-ordered allocation",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": true,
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
    // cudaMallocAsync(&device, size, stream) 从 GPU 内存池分配 size 字节, 操作排入指定 stream.
    // host 获得 device 指针后即可用它提交同一 stream 的后续任务, stream 顺序保证分配先完成.
    // 本例的 stream 队列: malloc(128 B) -> kernel -> D2H(128 B) -> free.
    // kernel 由 T0..T31 写入 [0,2,4,...,62], D2H 将这些值复制到 host.
    CUDA_CHECK(cudaMallocAsync(&device, sizeof(host), stream));
    async_alloc_kernel<<<1, 32, 0, stream>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(host, device, sizeof(host), cudaMemcpyDeviceToHost, stream));
    // cudaFreeAsync(device, stream) 将释放操作排在 D2H 拷贝之后, 此时 host 已提交所有使用 device 的任务.
    CUDA_CHECK(cudaFreeAsync(device, stream));
    // cudaStreamSynchronize 等待这条 stream 已提交的操作全部完成, 因此之后 host 数组可安全读取.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    verify::generated(host, [](int i) { return 2 * i; });
}
