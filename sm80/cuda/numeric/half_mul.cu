/* demo-meta
{
  "id": "sm80.cuda.numeric.half_mul",
  "title": "half mul",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__hmul"
  ],
  "variants": [],
  "knowledge_points": [
    "Half multiplication produces the binary16 product."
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

__global__ void half_mul_kernel(float a, float b, float* out) {
    // __hmul(a, b) 接收两个 half 操作数, 计算 a * b, 返回按最近偶数舍入的 half 结果.
    // a 和 b 为待乘的 half 值, 分别取 1.5 和 2.0.
    // __float2half 转换操作数, __half2float 将 half 乘积扩展到 FP32.
    // 结果为 3.0, 更一般的输入可能产生 FP16 舍入或范围溢出.
    out[threadIdx.x] = __half2float(__hmul(__float2half(a), __float2half(b)));
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half_mul_kernel<<<1, 32>>>(1.5f, 2.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 3.0f);
    CUDA_CHECK(cudaFree(device));
}
