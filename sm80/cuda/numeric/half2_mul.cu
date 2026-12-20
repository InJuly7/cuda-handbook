/* demo-meta
{
  "id": "sm80.cuda.numeric.half2_mul",
  "title": "half2 mul",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__hmul2"
  ],
  "variants": [],
  "knowledge_points": [
    "Packed half2 multiplication is componentwise."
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

__global__ void half2_mul_kernel(float* out) {
    // __hmul2(a, b) 接收两个 half2 操作数, 分别对 x 和 y 分量做 half 乘法.
    // __float2half2_rn(v): 将一个 FP32 标量按最近偶数舍入为 half, 复制到两个分量.
    // 本例 a = (1.5, 1.5), b = (2.0, 2.0), 逐分量相乘结果为 (3.0, 3.0).
    // __half22float2 将结果转换为 float2, .y 取其第二个分量 3.0.
    out[threadIdx.x] = __half22float2(__hmul2(__float2half2_rn(1.5f), __float2half2_rn(2.0f))).y;
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half2_mul_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 3.0f);
    CUDA_CHECK(cudaFree(device));
}
