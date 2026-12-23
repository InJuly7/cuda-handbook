/* demo-meta
{
  "id": "sm80.cuda.execution.function_qualifiers",
  "title": "Host/device/kernel function qualifiers",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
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

// __host__ __device__ 修饰同一个函数时, 分别生成 CPU 版本和 GPU 版本, 两侧都可调用.
__host__ __device__ int twice(int val) { return 2 * val; }
// __device__ 函数在 GPU 上执行, 可由 device 代码或 kernel 调用.
__device__ int next(int val) { return val + 1; }
__global__ void function_qualifiers_kernel(const int* in, int* output) {
    // __global__ 定义在 GPU 上执行的 kernel 入口, 返回类型为 void, Host 通过 <<<grid, block>>> 启动.
    // kernel 内调用 twice 的 device 版本和 next, 输出 2 * in[threadIdx.x] + 1.
    output[threadIdx.x] = next(twice(in[threadIdx.x]));
}
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    function_qualifiers_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    // Host 调用 twice 的 host 版本计算参考结果, 验证 CPU 和 GPU 版本的行为一致.
    verify::generated(host, [&](int i) { return twice(i) + 1; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
