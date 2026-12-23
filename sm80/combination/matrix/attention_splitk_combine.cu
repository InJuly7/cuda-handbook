/* demo-meta
{
  "id": "sm80.combination.matrix.attention_splitk_combine",
  "title": "Combine split-K attention outputs",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Normalized per-split vectors are merged with log-sum-exp weights, retaining the full attention result."
  ],
  "prerequisites": [
    "sm80.combination.matrix.online_softmax",
    "sm80.combination.reduction.softmax_merge_stats"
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

__global__ void attention_splitk_combine_kernel(const float* in, float m0, float m1, float s0, float s1, float* out) {
    int i = threadIdx.x;
    // 将同一个 query 对应的 K/V 序列分为两块 split, 设各 split 已独立计算完 attention.
    // m_j = split j 的 score 最大值, s_j=sum(exp(score-m_j)) 为局部分母.
    // y_j = sum(exp(score-m_j)*V)/s_j, 是各 split 已经完成归一化的局部输出向量.
    // 每个 lane i 处理该向量的一个分量, 本例直接给定两块的统计量 (m0,s0)=(2,3), (m1,s1)=(5,4).
    // 全局最大值 M=max(2,5)=5, 将局部分母统一到此基准: w_j=s_j*exp(m_j-M).
    // w0=3*exp(-3) 约 0.14936, w1=4*exp(0)=4, 全局分母为 w0+w1.
    float m = fmaxf(m0, m1);
    float w0 = s0 * expf(m0 - m), w1 = s1 * expf(m1 - m);
    float y0 = in[i], y1 = in[32 + i];
    // 乘 w_j 相当于恢复同一最大值基准下的各 split 分子, 相加后除以全局分母.
    // 例如 T0: y0=0,y1=8, 输出 (0*w0+8*w1)/(w0+w1) 约 7.71203.
    out[i] = (w0 * y0 + w1 * y1) / (w0 + w1);
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i < 32 ? i : i - 32 + 8;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    attention_splitk_combine_kernel<<<1, 32>>>(device_in, 2.f, 5.f, 3.f, 4.f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        double w0 = 3 * std::exp(-3.);
        return std::abs(host[i] - (w0 * i + 4 * (i + 8)) / (w0 + 4)) < 1e-5;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
