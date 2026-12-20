/* demo-meta
{
  "id": "sm80.cuda.runtime.device_synchronize",
  "title": "Device synchronization",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaDeviceSynchronize"
  ],
  "variants": [],
  "knowledge_points": [
    "cudaDeviceSynchronize waits for previously submitted device work and reports asynchronous failures."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memcpy",
    "sm80.cuda.runtime.last_error"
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

__global__ void device_synchronize_kernel(int* p) { *p = 42; }

int main() {
    int* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(int)));
    device_synchronize_kernel<<<1, 1>>>(p);
    CUDA_CHECK(cudaGetLastError());
    // 等待此前提交的 device 工作完成, 同时报告异步执行错误.
    CUDA_CHECK(cudaDeviceSynchronize());
    int value = 0;
    CUDA_CHECK(cudaMemcpy(&value, p, sizeof(int), cudaMemcpyDeviceToHost));
    verify::require(value == 42);
    CUDA_CHECK(cudaFree(p));
}
