/* demo-meta
{
  "id": "sm80.cuda.numeric.half_sub",
  "title": "half sub",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__hsub"
  ],
  "variants": [],
  "knowledge_points": [
    "Half subtraction computes the difference."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.half_conversion"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_fp16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void half_sub_kernel(float a, float b, float* out) {
    // __hsub(a, b) 接收两个 half 操作数, 计算 a - b, 返回按最近偶数舍入的 half 结果.
    // a: 被减数 (3.5). b: 减数 (2.0).
    // __float2half 将输入转换为 half, __half2float 将运算结果扩展为 FP32.
    // 3.5 - 2.0 = 1.5, 注意 a 和 b 的顺序决定结果.
    out[threadIdx.x] = __half2float(__hsub(__float2half(a), __float2half(b)));
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half_sub_kernel<<<1, 32>>>(3.5f, 2.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1.5f);
    CUDA_CHECK(cudaFree(device));
}
