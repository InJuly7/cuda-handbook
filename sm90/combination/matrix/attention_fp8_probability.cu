/* demo-meta
{
  "id": "sm90.combination.matrix.attention_fp8_probability",
  "title": "Probability scaling before FP8 PV multiplication",
  "stage": "sm90",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_90",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Scale softmax weights into FP8 dynamic range, multiply by V, and apply the reciprocal scale after accumulation."
  ],
  "prerequisites": [
    "sm90.combination.matrix.attention_fp8_scales"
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
#include <cuda_fp8.h>

// CUDA_CHECK(call): 检查 CUDA Runtime API 的调用结果.
// 执行 call 一次, 若返回值不是 cudaSuccess, 则打印文件名, 行号和错误信息并退出程序.
// call: 返回 cudaError_t 的 CUDA Runtime API 调用表达式.
#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void attention_fp8_probability_kernel(const float* in, float* out) {
    int i = threadIdx.x;
    float p = in[i];
    // 直接给定 p = (i % 4 + 1) / 128 (32 项之和为 0.625), 用于单独验证 PV 的概率量化步骤.
    // lane:        T0         T1         T2         T3         (每 4 个 lane 重复)
    // p:           1 / 128    2 / 128    3 / 128    4 / 128
    // p * 64:      0.5        1          1.5        2
    // FP8 编码:    0x30       0x38       0x3C       0x40
    // 每个 lane 将 p 放大 64 倍以降低下溢风险, 再量化为 FP8 E4M3 并转回 float.
    float p_scaled_fp8 = float(__nv_fp8_e4m3(p * 64));
    float v = in[32 + i];
    // 每个 lane 计算 p_scaled_fp8 * v, 整个 warp 求和后再统一除以 64.
    // T2 读取 in[2] = 3 / 128 和 in[34] = 3, 乘积为 1.5 * 3 = 4.5. 还原尺度后得到 9 / 128.
    float sum = p_scaled_fp8 * v;
    for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
    // 5 轮 XOR 依次合并 2, 4, 8, 16, 32 个线程的贡献. p 的总和为 0.625, 还原尺度后保留这组权重的原始总量.
    // 每个 lane 得到 sum = 78.5, 除以 64 得到 1.2265625. host 用原始权重计算 p * v 的总和进行验证.
    out[i] = sum / 64.f;
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i < 32 ? float(i % 4 + 1) / 128.f : float((i - 32) % 3 + 1);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    attention_fp8_probability_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    float v = 0;
    for (int i = 0; i < 32; ++i) v += (i % 4 + 1) * (i % 3 + 1) / 128.f;
    verify::all_equal(host, v);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
