/* demo-meta
{
  "id": "sm80.cuda.memory.device_malloc",
  "title": "Device heap allocation",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "device malloc",
    "device free"
  ],
  "variants": [],
  "knowledge_points": [
    "Device malloc/free allocate and release per-thread storage; each lane preserves its own initialized values."
  ],
  "prerequisites": [
    "sm80.cuda.memory.thread_private",
    "sm80.cuda.execution.function_qualifiers"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    511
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

// 32 个线程各自通过 malloc 在 GPU 的 heap (堆内存区域) 中分配一块独立的内存.
__global__ void device_malloc_kernel(const int* in, int* out) {
    // 每个线程请求 4*sizeof(int)=16 字节, malloc 失败时返回 nullptr.
    // 该 heap 的容量可在 host 用 cudaDeviceSetLimit(cudaLimitMallocHeapSize, bytes) 配置.
    // device malloc 分配的指针须用 device free 释放, host 的 cudaMalloc/cudaFree 使用另一套分配器.
    int* p = static_cast<int*>(malloc(4 * sizeof(int)));
    if (p == nullptr) {
        out[threadIdx.x] = -1;
        return;
    }
    // 例如 T5 分配 p=[5,6,7,8],
    // 取 p[5 % 4]=p[1]=6 写到 out[5].
    for (int i = 0; i < 4; ++i) p[i] = in[4 * threadIdx.x + i];
    out[threadIdx.x] = p[threadIdx.x % 4];
    // 结果已经写入 host 预先分配的 GPU 输出区, 当前线程可以释放自己的临时内存.
    free(p);
}
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[128];
    for (int i = 0; i < 128; ++i) host_in[i] = i / 4 + i % 4;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    device_malloc_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + i % 4; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
