/* demo-meta
{
  "id": "sm80.cuda.numeric.low_precision_bitcast",
  "title": "FP16/BF16 bit reinterpretation",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__ushort_as_half",
    "__half_as_ushort",
    "__bfloat16_as_ushort"
  ],
  "variants": [],
  "knowledge_points": [
    "Raw half and BF16 bit patterns preserve their encodings through reinterpretation."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.half_conversion",
    "sm80.cuda.numeric.bfloat16_conversion"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void low_precision_bitcast_kernel(unsigned short half_bits, float value, unsigned* out) {
    // 原始 16 位编码可以解释为 half 或 BF16, 保留其位模式.
    // __ushort_as_half(bits) 直接将 16 位整数编码解释为 FP16; __half_as_ushort 和 __bfloat16_as_ushort 反向提取编码.
    // 16 位编码格式 (S=符号位, E=指数位, F=小数位, Bias=指数偏置):
    // FP16: S[15] | E[14:10] (5 位) | F[9:0] (10 位), Bias=15.
    // BF16: S[15] | E[14:7]  (8 位) | F[6:0] (7 位),  Bias=127.
    // 对正规数, value = (-1)^S * 2^(E-Bias) * (1 + F/2^p), p 为小数位数.
    // 指数全 0 或全 1 的编码使用零, 次正规数, Inf/NaN 的特殊规则.
    //
    // 例 1: 1.0 = (+1) * 1.0 * 2^0.
    // FP16: 0 | 01111    | 0000000000 = 0x3c00, 2^(15-15) * (1+0/1024) = 1.0.
    // BF16: 0 | 01111111 | 0000000    = 0x3f80, 2^(127-127) * (1+0/128) = 1.0.
    //
    // 例 2: -2.5 = (-1) * 1.01 (二进制) * 2^1, 小数部分为 0.25.
    // FP16: 1 | 10000    | 0100000000 = 0xc100, -2^(16-15) * (1+256/1024) = -2.5.
    // BF16: 1 | 10000000 | 0100000    = 0xc020, -2^(128-127) * (1+32/128) = -2.5.
    // bitcast: unsigned short 0x3c00 (0011 1100 0000 0000) -> FP16 0x3c00 (0011 1100 0000 0000), 数值为 1.0.
    __half h = __ushort_as_half(half_bits);
    // 数值转换: FP32 1.0f = 0x3f800000 (0 | 01111111 | 00000000000000000000000).
    // nearest-even 舍入后得到 BF16 0x3f80 (0 | 01111111 | 0000000), 数值仍为 1.0.
    __nv_bfloat16 b = __float2bfloat16_rn(value);
    // 提取原始 16 位编码并零扩展到 unsigned: 0x00003c00 和 0x00003f80.
    out[2 * threadIdx.x] = __half_as_ushort(h);
    out[2 * threadIdx.x + 1] = __bfloat16_as_ushort(b);
}
int main() {
    unsigned host[64]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    low_precision_bitcast_kernel<<<1, 32>>>(0x3c00, 1.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i % 2 ? 0x3f80u : 0x3c00u; });

    CUDA_CHECK(cudaFree(device));
}
