/* demo-meta
{
  "id": "sm80.cuda.numeric.half_fma",
  "title": "half fma",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__hfma"
  ],
  "variants": [],
  "knowledge_points": [
    "Half FMA computes a multiply-add with one rounding."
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

__global__ void half_fma_kernel(float a, float b, float c, float* out) {
    // FMA = Fused Multiply-Add (融合乘加).
    // __hfma(a, b, c) 接收三个 half 值, 计算 a * b + c, 只对最终结果执行一次最近偶数舍入.
    // a 和 b 为乘数, c 为加数, 乘积不在中间单独舍入为 half.
    // 1.5 * 2.0 + 1.0 = 4.0, 返回 half, 再转换为 FP32 验证.
    // 常用于乘加密集的数值计算.
    out[threadIdx.x] = __half2float(__hfma(__float2half(a), __float2half(b), __float2half(c)));
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half_fma_kernel<<<1, 32>>>(1.5f, 2.0f, 1.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 4.0f);
    CUDA_CHECK(cudaFree(device));
}
