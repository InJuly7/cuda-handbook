/* demo-meta
{
  "id": "sm80.cuda.numeric.fmaf_rn",
  "title": "fmaf rn",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__fmaf_rn"
  ],
  "variants": [],
  "knowledge_points": [
    "Explicit round-to-nearest float FMA."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void fmaf_rn_kernel(float a, float b, float c, float* out) {
    // FMA = Fused Multiply-Add (融合乘加), _rn 表示最近偶数舍入.
    // __fmaf_rn(a, b, c) 接收三个 FP32 参数, 计算 a * b + c 后只舍入一次.
    // a 和 b 为乘数, c 为加数, 中间乘积保留所需精度直到完成加法.
    // 1.5 * 2.0 + 1.0 = 4.0, 返回 float.
    // 常用于 dot product, 矩阵乘法等乘加计算.
    out[threadIdx.x] = __fmaf_rn(a, b, c);
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    fmaf_rn_kernel<<<1, 32>>>(1.5f, 2.0f, 1.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 4.0f);
    CUDA_CHECK(cudaFree(device));
}
