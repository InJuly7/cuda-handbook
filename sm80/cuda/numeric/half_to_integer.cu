/* demo-meta
{
  "id": "sm80.cuda.numeric.half_to_integer",
  "title": "half to integer",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__half2int_rz",
    "__int2half_rn"
  ],
  "variants": [],
  "knowledge_points": [
    "Round toward zero truncates a negative fractional half.",
    "Integer-to-half conversion rounds to nearest; 2 is represented exactly."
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

__global__ void half_to_integer_kernel(float value, int integer, float* out) {
    // __half2int_rz(h): 将 half 转为 int, _rz = Round toward Zero (向零舍入).
    // -2.75 的小数部分被截去, 转换结果是 -2.
    // __int2half_rn(i): 将 int 转为 half, _rn 表示最近偶数舍入. 输入 2 得到 half 2.
    // __half2float(h) 将 half 扩展为 FP32, 所以两项相加是 -2.0f + 2.0f = 0.0f.
    // 向零舍入符合截去小数部分的行为, 负数 -2.75 也向 0 的方向变为 -2.
    out[threadIdx.x] = float(__half2int_rz(__float2half(value))) + __half2float(__int2half_rn(integer));
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half_to_integer_kernel<<<1, 32>>>(-2.75f, 2, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0.0f);
    CUDA_CHECK(cudaFree(device));
}
