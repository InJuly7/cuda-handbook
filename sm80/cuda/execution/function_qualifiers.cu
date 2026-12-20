/* demo-meta
{
  "id": "sm80.cuda.execution.function_qualifiers",
  "title": "Host/device/kernel function qualifiers",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__host__",
    "__device__",
    "__global__"
  ],
  "variants": [],
  "knowledge_points": [
    "A host-device function returns the same value on both sides; a global function executes on device and invokes a device function."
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

// __host__ __device__ 分别生成 host 版本和 device 版本的函数.
__host__ __device__ int twice(int val) { return 2 * val; }
// __device__ 定义可在 device 代码中调用的函数.
__device__ int next(int val) { return val + 1; }
// __global__ 定义在 device 上执行的 kernel 入口.
__global__ void function_qualifiers_kernel(int* output) { output[threadIdx.x] = next(twice(threadIdx.x)); }
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    function_qualifiers_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return twice(i) + 1; });
    CUDA_CHECK(cudaFree(device));
}
