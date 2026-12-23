/* demo-meta
{
  "id": "sm80.cuda.numeric.half2_conversion",
  "title": "half2 conversion",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__half22float2",
    "__float22half2_rn"
  ],
  "variants": [],
  "knowledge_points": [
    "A half2 holds two binary16 values; conversion preserves both component positions."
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

__global__ void half2_conversion_kernel(float2 input, float* out) {
    // half2 将两个 16 位 half 分量封装为一个 32 位对象.
    // make_float2(x, y): 生成含 x, y 两个 FP32 分量的 float2.
    // __float22half2_rn(a): 输入 float2, 分别将 x 和 y 按最近偶数舍入到 half, 返回 half2.
    // __half22float2(h): 将 half2 的低 16 位和高 16 位分别转换到 float2 的 x 和 y.
    // (1.5, 2.5) 转换后两分量均可精确表示, .y 取出第二个分量 2.5.
    out[threadIdx.x] = __half22float2(__float22half2_rn(input)).y;
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half2_conversion_kernel<<<1, 32>>>(make_float2(1.5f, 2.5f), device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 2.5f);
    CUDA_CHECK(cudaFree(device));
}
