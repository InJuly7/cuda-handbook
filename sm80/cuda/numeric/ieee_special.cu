/* demo-meta
{
  "id": "sm80.cuda.numeric.ieee_special",
  "title": "Floating-point special values",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "isinf",
    "isnan"
  ],
  "variants": [],
  "knowledge_points": [
    "CUDA FP32 supports signed zero, infinity, quiet NaN and subnormal values with default non-FTZ compilation."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.bitcast"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ],
  "pmpp_pdf_pages": [
    525,
    531
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void ieee_special_kernel(unsigned tiny_bits, unsigned inf_bits, unsigned nan_bits, float negative_zero, int* out) {
    // FP32 的 32 位由 1 位符号 s, 8 位指数 e 和 23 位尾数 f 构成.
    // s 为 0 取正号, 为 1 取负号. e 和 f 分别按无符号整数解释.
    // normal (正规数): 1 <= e <= 254, 数值 = (-1)^s * (1 + f * 2^-23) * 2^(e-127).
    // 指数偏置 (bias) 为 127, 实际指数为 e-127, 二进制有效数小数点前隐含 1, 不占用存储位.
    // 例如 1.0f 的 s=0, e=127, f=0, 数值为 (-1)^0 * (1+0) * 2^0 = 1.
    // subnormal (次正规数): e=0 且 f!=0, 数值 = (-1)^s * (f * 2^-23) * 2^-126.
    // 次正规数的二进制有效数小数点前为 0, 实际指数固定为 1-127=-126. e=0 且 f=0 表示有符号的零.
    // __uint_as_float(x) 保留 x 的 32 位二进制内容, 按 FP32 解释.
    // 0x00000001 的 s=0, e=0, f=1, 数值为 2^-23 * 2^-126 = 2^-149, 即最小正 subnormal.
    float tiny = __uint_as_float(tiny_bits);
    // 指数位全为 1 时, 尾数为 0 表示无穷大, 非零尾数表示 NaN.
    // 0x7f800000 的符号位为 0, 指数为 255, 尾数为 0, 表示 +inf.
    // 0x7fc00000 的符号位为 0, 指数为 255, 尾数最高位为 1, 表示 quiet NaN.
    float inf = __uint_as_float(inf_bits);
    float nan = __uint_as_float(nan_bits);
    // -0.0f 的符号位为 1, 指数和尾数均为 0, 即 0x80000000.
    // isinf(inf) 和 isnan(nan) 均为 true, 所有位表示和数值检查成立时输出 int 1.
    out[threadIdx.x] = tiny > 0 && __float_as_uint(tiny) == 1u && isinf(inf) && isnan(nan) && __float_as_uint(negative_zero) == 0x80000000u;
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    ieee_special_kernel<<<1, 32>>>(1u, 0x7f800000u, 0x7fc00000u, -0.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
