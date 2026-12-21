/* demo-meta
{
  "id": "sm80.cuda.runtime.pinned_host_alloc",
  "title": "Page-locked host allocation",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": true,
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
    // cudaHostAlloc 分配 CPU 内存, 并锁定对应的物理内存页 (page-locked/pinned memory).
    // 这些内存页不会被操作系统换出, GPU 的 DMA 引擎可以直接在 host 和 device 内存之间搬运数据.
    // 普通 pageable host 内存可能需要先复制到临时 pinned 内存, 再进行 DMA 传输.
    // cudaHostAlloc(pHost, size, flags): pHost 接收 CPU 地址, size 是分配的字节数, flags 指定内存属性.
    // 申请 32 * sizeof(int) = 128 字节, cudaHostAllocDefault 使用默认属性.
    CUDA_CHECK(cudaHostAlloc(&host, 32 * sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&device, 32 * sizeof(int)));
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));
    // host[0] = 1, host[1] = 2, ..., host[31] = 32.
    for (int i = 0; i < 32; ++i) host[i] = i + 1;
    // cudaMemcpyAsync(dst, src, count, kind, stream): 将 count 字节从 src 搬运到 dst, 任务提交到 stream.
    // cudaMemcpyAsync 提交 H2D 传输后 CPU 可以继续执行, 不必等待 DMA 完成.
    CUDA_CHECK(cudaMemcpyAsync(device, host, 32 * sizeof(int), cudaMemcpyHostToDevice, stream));
    // 等待 DMA 完成后才可以清零作为源缓冲区的 host 数组.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < 32; ++i) host[i] = 0;
    CUDA_CHECK(cudaMemcpyAsync(host, device, 32 * sizeof(int), cudaMemcpyDeviceToHost, stream));
    // 等待 D2H 传输完成后, CPU 才能读取 host 数组中的结果.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // D2H 将 device 中保存的 1~32 恢复到已清零的 host 数组.
    verify::generated(host, 32, [&](int i) { return i + 1; });
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFreeHost(host));  // 释放 cudaHostAlloc 分配的 pinned host 内存.
}
