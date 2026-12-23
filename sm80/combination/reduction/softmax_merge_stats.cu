/* demo-meta
{
  "id": "sm80.combination.reduction.softmax_merge_stats",
  "title": "Merge split softmax statistics",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each segment has a local maximum and exponential sum; rebasing all sums to the global maximum yields the full-row denominator."
  ],
  "prerequisites": [
    "sm80.combination.reduction.stable_softmax"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <algorithm>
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

__global__ void softmax_merge_stats_kernel(const float* in, float* out) {
    __shared__ float maxima[2], sums[2];
    int lane = threadIdx.x;
    // 一行共 64 个元素, 分成两段 (segment), 由同一个 warp 先后处理.
    // part=0: 元素下标 0~31,  数据值 [0,1,2,...,7] 重复 4 次,  m0=7.
    // part=1: 元素下标 32~63, 数据值 [11,12,...,18] 重复 4 次, m1=18.
    // T0 先处理下标 0, 再处理下标 32; T31 先处理下标 31, 再处理下标 63.
    // 每段单独求最大值 m_j 和稳定指数和 s_j=sum(exp(v-m_j)), 两段的 s_j 均约 6.32578.
    for (int part = 0; part < 2; ++part) {
        int i = part * 32 + lane;
        float v = in[i], m = v;
        for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
        float s = expf(v - m);
        for (int d = 16; d; d /= 2) s += __shfl_xor_sync(0xffffffff, s, d);
        if (lane == 0) {
            maxima[part] = m;
            sums[part] = s;
        }
    }
    // T0 已将两个 segment 的 m_j,s_j 写入 shared, 等待 warp 同步后所有 lane 都能读取.
    __syncwarp();
    float m = fmaxf(maxima[0], maxima[1]);
    // 全局最大值 M=max(7,18)=18. 由于两个 s_j 的基准不同, 直接相加不能得到全局指数和.
    // exp(v-M)=exp(v-m_j)*exp(m_j-M), 所以每段的指数和都乘该段的缩放因子.
    // segment 0: s0*exp(7-18)
    // segment 1: s1*exp(18-18)=s1
    // 合并后的公共分母 total=s0*exp(7-18)+s1, 约 6.32589.
    // 每个 lane 用此分母同时写出两段 softmax 概率, 64 个结果合起来的和约为 1.
    float total = sums[0] * expf(maxima[0] - m) + sums[1] * expf(maxima[1] - m);
    out[lane] = expf(in[lane] - m) / total;
    out[32 + lane] = expf(in[32 + lane] - m) / total;
}
int main() {
    float host_in[64], host_out[64]{};
    for (int i = 0; i < 64; ++i) host_in[i] = float(i % 8 + 11 * (i / 32));
    float *device_in = nullptr, *device_out = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMalloc(&device_out, sizeof(host_out)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));

    softmax_merge_stats_kernel<<<1, 32>>>(device_in, device_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host_out, device_out, sizeof(host_out), cudaMemcpyDeviceToHost));
    double m = *std::max_element(host_in, host_in + 64);
    double s = 0;
    for (int i = 0; i < 64; ++i) s += std::exp(double(host_in[i]) - m);
    verify::check_indices(64, [&](int i) { return std::abs(host_out[i] - std::exp(double(host_in[i]) - m) / s) < 1e-6; });

    CUDA_CHECK(cudaFree(device_in));
    CUDA_CHECK(cudaFree(device_out));
}
