/* demo-meta
{
  "id": "sm80.cuda.execution.forceinline",
  "title": "Device inline function",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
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

// __device__ 表示函数运行在 GPU 上, __forceinline__ 要求编译器将其函数体内联到调用处.
// 内联后调用 twice(n) 可直接展开为 2 * n, 减少函数调用开销, 也便于进一步优化.
// 适合短小且频繁调用的 device 函数, 过度内联可能增加指令代码大小.
__device__ __forceinline__ int twice(int n) { return 2 * n; }

__global__ void forceinline_kernel(const int* in, int* out) {
    // T0 调用 twice(0) 得到 0, T31 调用 twice(31) 得到 62. 这里只验证计算结果.
    out[threadIdx.x] = twice(in[threadIdx.x]);
}
int main() {
    int *device = nullptr, host[32]{};
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    forceinline_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return 2 * i; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
