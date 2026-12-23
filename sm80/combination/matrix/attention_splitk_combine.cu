/* demo-meta
{
  "id": "sm80.combination.matrix.attention_splitk_combine",
  "title": "Combine split-K attention outputs",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": true,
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

__global__ void attention_splitk_combine_kernel(const float* in, float m_old, float m_curr, float l_old, float l_curr, float* out) {
    int i = threadIdx.x;
    // 背景: 一个 query q 与 64 个 K/V token 计算 attention, 输出向量 O 有 32 个分量.
    // K/V 按 token 维度分成两个 split, 每块 32 个 token.
    // 第一轮: q 与 K[0..31], V[0..31] 计算局部 attention, 得到 (m_old, l_old, o_old).
    // 第二轮: q 与 K[32..63], V[32..63] 计算局部 attention, 得到 (m_curr, l_curr, o_curr).
    // 每个 split 独立计算 m=max(score), l=sum(exp(score-m)), o=sum(exp(score-m)*V)/l.
    // o 是已归一化的局部 attention 输出向量, m 和 l 是该 split 的最大值与 Softmax 分母.
    // 本实验直接接收两个 split 已计算好的统计量和输出, 每个 lane 处理 o 的一个分量.
    // in[0..31] 保存 o_old, in[32..63] 保存 o_curr; (m_old,l_old)=(2,3), (m_curr,l_curr)=(5,4).
    // 合并两块时先求 m_new, 并将两个局部分母都转换到 m_new 的基准.
    float m_new = fmaxf(m_old, m_curr);
    float alpha = expf(m_old - m_new);
    float beta = expf(m_curr - m_new);
    // m_new=5, alpha=exp(-3), beta=1, 合并后的全局分母 l_new 约 4.14936.
    float l_new = alpha * l_old + beta * l_curr;
    float o_old = in[i], o_curr = in[32 + i];
    // l_old*o_old 和 l_curr*o_curr 恢复局部分子, 分别乘 alpha 和 beta 统一最大值基准.
    // 例如 T0: o_old=0,o_curr=8, o_new=(alpha*3*0+beta*4*8)/l_new 约 7.71203.
    float o_new = (alpha * l_old * o_old + beta * l_curr * o_curr) / l_new;
    // (m_new,l_new,o_new) 对应 q 与全部 64 个 K/V 的 attention 结果, 可继续合并下一个 split.
    out[i] = o_new;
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
    double alpha = std::exp(-3.0), beta = 1.0;
    double l_new = alpha * 3 + beta * 4;
    verify::check_indices(32, [&](int i) {
        double o_new = (alpha * 3 * host_in[i] + beta * 4 * host_in[32 + i]) / l_new;
        return std::abs(host[i] - o_new) < 1e-5;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
