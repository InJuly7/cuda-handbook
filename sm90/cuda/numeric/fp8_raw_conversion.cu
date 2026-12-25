/* demo-meta
{
  "id": "sm90.cuda.numeric.fp8_raw_conversion",
  "title": "FP8 raw conversion",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_90",
  "learned": true,
  "primitives": [
    "__nv_cvt_float_to_fp8",
    "__nv_cvt_fp8_to_halfraw"
  ],
  "variants": [],
  "knowledge_points": [
    "Raw FP8 encoding of 1.0 in E4M3 is 0x38; conversion to half preserves the value."
  ],
  "prerequisites": [
    "sm90.cuda.numeric.fp8_conversion"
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
#include <cuda_fp16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void fp8_raw_conversion_kernel(float input, int* out) {
    // FP8 共 8 位. __NV_E4M3 指定布局 S|EEEE|MMM, 指数偏置 bias=7, 尾数位数 k=3.
    // S 是符号位 (0 正, 1 负), E 和 M 分别是指数位和尾数位按无符号整数读出的值.
    // 对正规数, 数值 = (-1)^S * (1 + M / 2^k) * 2^(E - bias).
    // 括号里的 1 是隐含的整数位. 小数点后各位的权重依次是 1/2, 1/4, 1/8.
    // 输入 1.0 = (1 + 0/8) * 2^0, 所以 S=0, M=0, E=0 + 7=7.
    // __nv_cvt_float_to_fp8 将 FP32 转成 FP8, bits 保存原始编码 0|0111|000 = 0x38.
    // __NV_SATFINITE 将超出范围的有限值饱和到同符号的最大有限值.
    __nv_fp8_storage_t bits = __nv_cvt_float_to_fp8(input, __NV_SATFINITE, __NV_E4M3);
    // __nv_cvt_fp8_to_halfraw 先按 E4M3 读出 0x38 的值, 再转成 FP16.
    // 0|0111|000: (-1)^0 * (1 + 0/8) * 2^(7 - 7) = 1.0.
    // FP16 有 10 位尾数, bias=15. 同一个 1.0 对应 E=0 + 15=15, M=0.
    // raw 保存 FP16 的原始编码 0|01111|0000000000 = 0x3C00.
    __half_raw raw = __nv_cvt_fp8_to_halfraw(bits, __NV_E4M3);
    // __half value(raw) 用这 16 位构造 half, 位模式保持为 0x3C00.
    __half value(raw);
    // raw.x 是 FP16 的原始 16 位编码. 依次检查 FP8 编码, FP16 编码和转回 FP32 的值.
    out[threadIdx.x] = bits == 0x38 && raw.x == 0x3C00 && __half2float(value) == 1.0f;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    fp8_raw_conversion_kernel<<<1, 32>>>(1.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
