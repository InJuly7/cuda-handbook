/* demo-meta
{
  "id": "sm80.cuda.memory.mapped_host_memory",
  "title": "Mapped host memory",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaHostGetDevicePointer"
  ],
  "variants": [
    "cudaHostAllocMapped"
  ],
  "knowledge_points": [
    "A mapped pinned allocation is accessible through a device pointer; host reads after synchronization."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.pinned_host_alloc",
    "sm80.cuda.runtime.device_synchronize"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    506,
    507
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

__global__ void mapped_host_memory_kernel(int* p) { p[threadIdx.x] += 1; }
int main() {
    int *host = nullptr, *device = nullptr;
    CUDA_CHECK(cudaHostAlloc(&host, 32 * sizeof(int), cudaHostAllocMapped));
    // 取得映射后的 host allocation 在 device 端可访问的地址, kernel 可直接访问 host 存储.
    CUDA_CHECK(cudaHostGetDevicePointer(&device, host, 0));
    for (int i = 0; i < 32; ++i) host[i] = i;
    mapped_host_memory_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    verify::generated(host, 32, [&](int i) { return i + 1; });
    CUDA_CHECK(cudaFreeHost(host));
}
