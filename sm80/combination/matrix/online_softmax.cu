/* demo-meta
{
  "id": "sm80.combination.matrix.online_softmax",
  "title": "Online softmax with weighted values",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Streaming tiles update the running max, denominator, and numerator by rescaling old state before adding new terms."
  ],
  "prerequisites": [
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

__global__ void online_softmax_kernel(const float* scores, const float* values, float* out) {
    int lane = threadIdx.x;
    // 用一个 warp 依次处理两块 score/V, 每块有 32 对元素, 最终计算 sum(softmax(score_i)*v_i).
    // m_old = 已处理 score 的最大值.
    // l_old = sum(exp(score_i-m_old)), 稳定 softmax 分母.
    // y_old = sum(exp(score_i-m_old)*v_i), 尚未除以分母的加权和.
    // 初始尚未处理任何元素: m_old=-Inf, l_old=0, y_old=0.
    float m_old = -INFINITY, l_old = 0, y_old = 0;
    for (int tile = 0; tile < 2; ++tile) {
        float score = scores[tile * 32 + lane];
        float v = values[tile * 32 + lane];
        // tile=0: score=[0,0.125,...,3.875], v=[0,1,2,3,4,0,...], m_curr=3.875
        // tile=1: score=[2.125,2.25,...,6], v=[1,2,3,4,5,1,...], m_curr=6
        // XOR shuffle 归约当前块的最大值 m_curr, 每个 lane 得到相同的 m_curr.
        float m_curr = score;
        for (int d = 16; d; d /= 2) m_curr = fmaxf(m_curr, __shfl_xor_sync(0xffffffff, m_curr, d));
        // m_new=max(m_old,m_curr) 是合并旧数据和当前块后的新最大值.
        float m_new = fmaxf(m_old, m_curr);
        // 当前块统一以 m_new 为基准计算指数和 l_curr=sum(w), 加权值和 y_curr=sum(w*v).
        float w = expf(score - m_new), l_curr = w, y_curr = w * v;
        for (int d = 16; d; d /= 2) {
            l_curr += __shfl_xor_sync(0xffffffff, l_curr, d);
            y_curr += __shfl_xor_sync(0xffffffff, y_curr, d);
        }
        // 旧项以 m_old 为基准, 当前块以 m_new 为基准, 旧项须乘缩放因子 alpha=exp(m_old-m_new).
        // tile=0: m_new=3.875, alpha=exp(-Inf)=0, 得到 l_new 约 8.35454, y_new 约 15.55124.
        // tile=1: m_new=6, alpha=exp(3.875-6)=exp(-2.125), l_old,y_old 都乘该因子.
        float alpha = expf(m_old - m_new);
        float l_new = l_old * alpha + l_curr;
        float y_new = y_old * alpha + y_curr;
        // 保存合并后的统计量, 供下一个 tile 继续使用.
        m_old = m_new;
        l_old = l_new;
        y_old = y_new;
    }
    // 处理完两块后 l_old 约 9.35235, y_old 约 25.76311, 每个 lane 写出相同的 y_old/l_old 约 2.75472.
    // 这种递推只需保留 m_old,l_old,y_old, 无需保存已经处理的全部 score 或 softmax 概率.
    out[lane] = y_old / l_old;
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_scores[64];
    for (int i = 0; i < 64; ++i) host_scores[i] = float(i % 32 + i / 32 * 17) / 8;
    float* device_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&device_scores, sizeof(host_scores)));
    CUDA_CHECK(cudaMemcpy(device_scores, host_scores, sizeof(host_scores), cudaMemcpyHostToDevice));
    float host_values[64];
    for (int i = 0; i < 64; ++i) host_values[i] = float((i % 32) % 5 + i / 32);
    float* device_values = nullptr;
    CUDA_CHECK(cudaMalloc(&device_values, sizeof(host_values)));
    CUDA_CHECK(cudaMemcpy(device_values, host_values, sizeof(host_values), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    online_softmax_kernel<<<1, 32>>>(device_scores, device_values, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    double l_ref = 0, y_ref = 0;
    for (int t = 0; t < 2; ++t)
        for (int i = 0; i < 32; ++i) {
            double w = std::exp((i + t * 17) / 8.);
            l_ref += w;
            y_ref += w * (i % 5 + t);
        }
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - y_ref / l_ref) < 1e-5; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_scores));
    CUDA_CHECK(cudaFree(device_values));
}
