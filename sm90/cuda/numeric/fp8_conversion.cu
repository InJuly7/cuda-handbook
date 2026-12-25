/* demo-meta
{
  "id": "sm90.cuda.numeric.fp8_conversion",
  "title": "FP8 conversion",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_90",
  "learned": true,
  "primitives": [
    "__nv_fp8_e4m3",
    "__nv_fp8_e5m2"
  ],
  "variants": [],
  "knowledge_points": [
    "Finite exactly representable numbers survive E4M3 and E5M2 conversions."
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
#include <cuda_fp8.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void fp8_conversion_kernel(float x, float y, int* out) {
    // FP8 共 8 位.
    // S 是符号位 (0 正, 1 负),
    // E 和 M 分别是指数位和尾数位按无符号整数读出的值.
    // 设尾数有 k 位. 对正规数, 数值 = (-1)^S * (1 + M / 2^k) * 2^(E - bias).
    // 括号里的 1 是隐含的整数位. 小数点后各位的权重依次是 1/2, 1/4, 1/8, ...
    // E4M3: S|EEEE|MMM, bias=7, k=3, 最大有限值 448.
    // 0|0111|100 (0x3C): E=7, M=4. 尾数的 100 表示 4/8=0.5.
    // (-1)^0 * (1 + 4/8) * 2^(7 - 7) = 1.5 * 1 = 1.5.
    // E5M2: S|EEEEE|MM, bias=15, k=2, 最大有限值 57344.
    // 0|10000|00 (0x40): E=16, M=0. 去掉指数偏置后得到 16 - 15 = 1.
    // (-1)^0 * (1 + 0/4) * 2^(16 - 15) = 1.0 * 2 = 2.0.
    // 构造函数将 FP32 按最近偶数舍入为 FP8, 范围外的有限值使用同符号最大有限值饱和.
    // float(obj) 解码 FP8 并扩展为 FP32, 两种输入均可精确表示, 因此转回原值.
    __nv_fp8_e4m3 a(x);
    __nv_fp8_e5m2 b(y);
    out[threadIdx.x] = float(a) == 1.5f && float(b) == 2.0f;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    fp8_conversion_kernel<<<1, 32>>>(1.5f, 2.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
