/* demo-meta
{
  "id": "sm80.combination.reduction.stable_softmax",
  "title": "Stable warp softmax",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Subtract the row maximum before exponentiation and reduce the denominator over the same warp."
  ],
  "prerequisites": [
    "sm80.combination.warp.warp_reduce",
    "sm80.ptx.numeric.ex2_approx"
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void stable_softmax_kernel(float* out) {
    int i = threadIdx.x;
    float v = 1000 + float(i % 8);
    // 第一轮 XOR shuffle 归约全行最大值 m; 此处输入约为 1000, 直接 expf 会溢出.
    float m = v;
    for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    // 指数计算前减去该行最大值, 使所有 expf 的输入均小于等于 0.
    float e = expf(v - m), s = e;
    for (int d = 16; d; d /= 2) s += __shfl_xor_sync(0xffffffff, s, d);
    // 第二轮归约得到 sum(exp(v-m)), 每个 lane 使用公共分母归一化, 全行输出之和约为 1.
    out[i] = e / s;
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    stable_softmax_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    double sum = 0;
    for (int i = 0; i < 32; ++i) sum += std::exp(double(i % 8 - 7));
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - std::exp(double(i % 8 - 7)) / sum) < 1e-6; });

    CUDA_CHECK(cudaFree(device));
}
