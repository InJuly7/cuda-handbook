/* demo-meta
{
  "id": "sm80.cuda.numeric.half_add",
  "title": "half add",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__hadd"
  ],
  "variants": [],
  "knowledge_points": [
    "Half addition returns a half-precision result."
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

__global__ void half_add_kernel(float a, float b, float* out) {
    // __hadd(a, b) 接收两个 half 操作数, 计算 a + b, 返回按最近偶数舍入的 half 结果.
    // __float2half 将 1.5f 和 2.0f 转换为 half, 相加得到 half 3.5.
    // __half2float 将该结果扩展为 FP32, 便于写入 float 类型的 out.
    // 运算结果的精度由 half 决定, 转换回 FP32 无法恢复已发生的舍入损失.
    out[threadIdx.x] = __half2float(__hadd(__float2half(a), __float2half(b)));
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half_add_kernel<<<1, 32>>>(1.5f, 2.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 3.5f);
    CUDA_CHECK(cudaFree(device));
}
