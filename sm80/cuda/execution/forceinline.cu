/* demo-meta
{
  "id": "sm80.cuda.execution.forceinline",
  "title": "Device inline function",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__forceinline__"
  ],
  "variants": [],
  "knowledge_points": [
    "A force-inline device function is usable from a kernel; the result checks its function semantics."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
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

// __forceinline__ 要求编译器在调用处内联这个 device 函数.
__device__ __forceinline__ int twice(int n) { return 2 * n; }

__global__ void forceinline_kernel(int* out) { out[threadIdx.x] = twice(threadIdx.x); }
int main() {
    int *device = nullptr, host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    forceinline_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return 2 * i; });
    CUDA_CHECK(cudaFree(device));
}
