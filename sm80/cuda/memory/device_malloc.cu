/* demo-meta
{
  "id": "sm80.cuda.memory.device_malloc",
  "title": "Device heap allocation",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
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

// device malloc 从 device heap 分配内存, 每个线程管理并释放自己的分配.
__global__ void device_malloc_kernel(int* out) {
    int* p = static_cast<int*>(malloc(4 * sizeof(int)));
    if (p == nullptr) {
        out[threadIdx.x] = -1;
        return;
    }
    for (int i = 0; i < 4; ++i) p[i] = threadIdx.x + i;
    out[threadIdx.x] = p[threadIdx.x % 4];
    free(p);
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    device_malloc_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + i % 4; });
    CUDA_CHECK(cudaFree(device));
}
