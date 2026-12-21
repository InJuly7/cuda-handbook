/* demo-meta
{
  "id": "sm80.cuda.memory.managed_memory",
  "title": "Managed memory",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cudaMallocManaged"
  ],
  "variants": [],
  "knowledge_points": [
    "CPU and GPU access the same allocation with one pointer; device synchronization is required before CPU consumes the output."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.unified_addressing",
    "sm80.cuda.runtime.device_synchronize"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    508,
    509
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

__global__ void managed_memory_kernel(int* values) {
    // 每个线程直接访问 managed 数组, T1 将 values[1] 从 1 改为 2, T31 从 31 改为 62.
    values[threadIdx.x] *= 2;
}
int main() {
    int* values = nullptr;
    // cudaMallocManaged(ptr, size, flags = cudaMemAttachGlobal) 分配统一内存, ptr 接收可供 CPU/GPU 使用的地址.
    // CPU 和 GPU 使用同一个 values 指针访问 32 个 int, CUDA 负责数据的访问和必要迁移.
    CUDA_CHECK(cudaMallocManaged(&values, 32 * sizeof(int)));
    // CPU 直接写入 0~31, 无需显式执行 H2D 拷贝.
    for (int i = 0; i < 32; ++i) values[i] = i;
    managed_memory_kernel<<<1, 32>>>(values);
    CUDA_CHECK(cudaGetLastError());
    // 等待 kernel 将每个元素乘以 2, CPU 随后可直接读取 0, 2, ..., 62.
    CUDA_CHECK(cudaDeviceSynchronize());
    verify::generated(values, 32, [&](int i) { return 2 * i; });
    CUDA_CHECK(cudaFree(values));
}
