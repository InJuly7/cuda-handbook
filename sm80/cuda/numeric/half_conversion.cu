/* demo-meta
{
  "id": "sm80.cuda.numeric.half_conversion",
  "title": "half conversion",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__float2half",
    "__float2half_rn",
    "__half2float"
  ],
  "variants": [],
  "knowledge_points": [
    "FP32 midpoint values round to the binary16 neighbor with an even least significant significand bit and are converted back to FP32."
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
#include <cuda_fp16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void half_conversion_kernel(const float* in, float* out) {
    // __float2half_rn(a): 将输入的 FP32 值 a 转换为 FP16 (half), 使用 _rn 舍入模式.
    // _rn = Round to Nearest, Ties to Even (就近舍入, 中点取偶).
    // 非中点: 选择数值距离最近的 FP16 值, 无论该值的尾数最低位是 0 还是 1.
    // 恰好位于两个相邻 FP16 值的中点: 两侧距离相同, 选择尾数最低位为 0 (偶数) 的值.
    // __half2float(h): h 为 half, 返回对应的 FP32 值, 可以精确扩展原有 half 值.

    // FP16 (half) 是 16 位浮点数, 1 位符号, 5 位指数, 10 位尾数字段.
    // FP16 正规数的编码: 符号位 S (1 bit) | 指数位 E (5 bit) | 尾数字段 F (10 bit).
    // 数值 = (-1)^S * 2^(E - 15) * (1 + F / 1024), 指数偏置为 15, F 为尾数字段的无符号整数值.
    // 在 [1.0, 2.0) 范围内, 相邻 FP16 值的间隔为 2^-10 = 1 / 1024.
    // 0x3c00: 0 | 01111 | 0000000000 (S = 0, E = 15, F = 0).
    //         (-1)^0 * 2^(15 - 15) * (1 + 0 / 1024) = 1.0, 尾数最低位为 0 (偶).

    // 0x3c01: 0 | 01111 | 0000000001 (S = 0, E = 15, F = 1).
    //         (-1)^0 * 2^(15 - 15) * (1 + 1 / 1024) = 1.0009765625, 尾数最低位为 1 (奇).

    // 0x3c02: 0 | 01111 | 0000000010 (S = 0, E = 15, F = 2).
    //         (-1)^0 * 2^(15 - 15) * (1 + 2 / 1024) = 1.001953125, 尾数最低位为 0 (偶).

    // lane 0~15 输入 1.0 + 1 / 2048, 位于 0x3c00 和 0x3c01 的中点, 向下舍入到 0x3c00.
    // lane 16~31 输入 1.0 + 3 / 2048, 位于 0x3c01 和 0x3c02 的中点, 向上舍入到 0x3c02.
    float value = in[threadIdx.x];
    out[threadIdx.x] = __half2float(__float2half_rn(value));
}

int main() {
    float* device = nullptr;
    float host[32]{};
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = 1.0f + (i < 16 ? 1.0f : 3.0f) / 2048.0f;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half_conversion_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i < 16 ? 1.0f : 1.0f + 2.0f / 1024.0f; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
