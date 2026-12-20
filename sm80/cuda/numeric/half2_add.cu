/* demo-meta
{
  "id": "sm80.cuda.numeric.half2_add",
  "title": "half2 add",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__hadd2"
  ],
  "variants": [],
  "knowledge_points": [
    "Packed half2 addition is componentwise."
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

__global__ void half2_add_kernel(float* out) {
    // __hadd2(a, b) 接收两个 half2 操作数, 分别对 x 和 y 分量做 half 加法.
    // __float2half2_rn(v): 将一个 FP32 标量按最近偶数舍入为 half, 复制到两个分量.
    // 本例 a = (1.5, 1.5), b = (2.0, 2.0), 逐分量相加结果为 (3.5, 3.5).
    // __half22float2 将结果转换为 float2, .x 取其第一个分量 3.5.
    // half2 在同一个线程中表示成对的 FP16 值, 可用于成对算术.
    out[threadIdx.x] = __half22float2(__hadd2(__float2half2_rn(1.5f), __float2half2_rn(2.0f))).x;
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half2_add_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 3.5f);
    CUDA_CHECK(cudaFree(device));
}
