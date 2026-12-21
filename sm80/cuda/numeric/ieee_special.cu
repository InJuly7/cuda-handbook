/* demo-meta
{
  "id": "sm80.cuda.numeric.ieee_special",
  "title": "Floating-point special values",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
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

__global__ void ieee_special_kernel(int* out) {
    // FP32 的 32 位由 1 位符号, 8 位指数和 23 位尾数构成.
    // __uint_as_float(x) 保留 x 的 32 位二进制内容, 按 FP32 解释.
    // 0x00000001 的指数位为 0, 尾数仅最低位为 1, 数值是最小正 subnormal 2^-149.
    float tiny = __uint_as_float(1u);
    // 指数位全为 1 时, 尾数为 0 表示无穷大, 非零尾数表示 NaN.
    // 0x7f800000 的符号位为 0, 指数为 255, 尾数为 0, 表示 +inf.
    // 0x7fc00000 的符号位为 0, 指数为 255, 尾数最高位为 1, 表示 quiet NaN.
    float inf = __uint_as_float(0x7f800000u);
    float nan = __uint_as_float(0x7fc00000u);
    // -0.0f 的符号位为 1, 指数和尾数均为 0, 即 0x80000000.
    // isinf(inf) 和 isnan(nan) 均为 true, 所有位表示和数值检查成立时输出 int 1.
    out[threadIdx.x] = tiny > 0 && __float_as_uint(tiny) == 1u && isinf(inf) && isnan(nan) && __float_as_uint(-0.0f) == 0x80000000u;
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    ieee_special_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
