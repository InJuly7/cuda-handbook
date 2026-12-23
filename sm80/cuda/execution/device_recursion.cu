/* demo-meta
{
  "id": "sm80.cuda.execution.device_recursion",
  "title": "Recursive device function",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__noinline__",
    "device recursion"
  ],
  "variants": [],
  "knowledge_points": [
    "A bounded recursive device call computes a triangular number for each lane."
  ],
  "prerequisites": [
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

// sum_to(n) 在 GPU 的当前线程中计算 1+2+...+n, n=0 时结束递归.
// 例如 sum_to(3) -> 3+sum_to(2) -> 3+2+sum_to(1) -> 3+2+1+0 = 6.
// __noinline__ 禁止将函数展开到调用处, 递归调用消耗线程自己的调用栈.
__device__ __noinline__ int sum_to(int n) { return n == 0 ? 0 : n + sum_to(n - 1); }

// T0..T31 分别从 n=0..31 开始递归, 返回 0,1,3,6,10,...,496.
__global__ void device_recursion_kernel(const int* in, int* out) { out[threadIdx.x] = sum_to(in[threadIdx.x]); }
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    device_recursion_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i * (i + 1) / 2; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
