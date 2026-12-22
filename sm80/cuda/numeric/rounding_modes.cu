/* demo-meta
{
  "id": "sm80.cuda.numeric.rounding_modes",
  "title": "Explicit addition rounding",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__fadd_rn",
    "__fadd_ru",
    "__fadd_rd",
    "__fadd_rz"
  ],
  "variants": [],
  "knowledge_points": [
    "At half an ULP, round-nearest ties to even; round-up reaches the next representable float."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.bitcast"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ],
  "pmpp_pdf_pages": [
    531,
    532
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

__global__ void rounding_modes_kernel(int* out) {
    // C++ 浮点字面量有两种指数写法. 后缀 f 表示 float, 不加 f 默认是 double.
    // 十进制: 1e5f = 1 * 10^5, 1e-5f = 1 * 10^-5, e 后面是以 10 为底的指数.
    // 十六进制: 0x1p-24f = 1 * 2^-24, 约为 5.96e-8f.
    // 0x 表示尾数使用十六进制, p 表示乘以 2 的幂, p 后面的指数仍使用十进制书写.
    // 十六进制浮点字面量必须包含 p 指数, 即使指数为 0 也必须写 p0.
    // 十六进制小数部分每往右一位, 位权就除以 16, 第 n 位的权重为 16^-n.
    // 0x1.000002 中的 2 位于小数点后第 6 位, 所以该小数位的值为 2 * 16^-6.
    // 16 = 2^4, 所以 2 * 16^-6 = 2 * 2^-24 = 2^-23.
    // 0x1.000002p0f = (1 + 2 * 16^-6) * 2^0 = 1 + 2^-23, 约为 1.000000119f.
    // FP32 的有效精度为 24 个二进制位, [1,2) 的相邻数值间隔(1 ULP)为 2^-23.
    // b = 2^-24 恰好是这个间隔的一半, 十六进制浮点字面量可以精确表达它.
    float a = 1.0f, b = 0x1p-24f;
    // 精确和 1+2^-24 位于两个可表示值 1.0f (0x3f800000) 和 1+2^-23 (0x3f800001) 的正中间.
    // __fadd_rn(a,b): 最近偶数舍入, 中点取最低尾数位为 0 的 1.0f.
    // __fadd_ru(a,b): 向正无穷舍入, 得到 1+2^-23, 十六进制浮点字面量为 0x1.000002p0f.
    // __fadd_rd(a,b): 向负无穷舍入, 得到 1.0f.
    // __fadd_rz(a,b): round toward zero (向零舍入), 选绝对值较小的相邻可表示值, 得到 1.0f.
    // 例如精确和为 -1-2^-24 时, rz 得到 -1.0f, rd 得到 -0x1.000002p0f.
    // 四个比较条件均成立, 每个 lane 将 true 转为 int 1 写入 out.
    out[threadIdx.x] = __fadd_rn(a, b) == 1.0f && __fadd_ru(a, b) == 0x1.000002p0f && __fadd_rd(a, b) == 1.0f && __fadd_rz(a, b) == 1.0f;
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    rounding_modes_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
