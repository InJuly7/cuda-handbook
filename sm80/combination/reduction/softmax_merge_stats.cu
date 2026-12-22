/* demo-meta
{
  "id": "sm80.combination.reduction.softmax_merge_stats",
  "title": "Merge split softmax statistics",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": false,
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

__global__ void softmax_merge_stats_kernel(float* out) {
    __shared__ float maxima[2], sums[2];
    int lane = threadIdx.x;
    // 分别处理两个 32 元素 segment; 每段保存稳定 softmax 的统计量 (m, s), s=sum(exp(v-m)).
    for (int part = 0; part < 2; ++part) {
        float v = float(lane % 8 + part * 11), m = v;
        for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
        float s = expf(v - m);
        for (int d = 16; d; d /= 2) s += __shfl_xor_sync(0xffffffff, s, d);
        if (lane == 0) {
            maxima[part] = m;
            sums[part] = s;
        }
    }
    __syncwarp();
    float m = fmaxf(maxima[0], maxima[1]);
    // 先将各 segment 的指数和转换到全局最大值基准, 再合并分母.
    // 合并公式 M=max(m0,m1), S=s0*exp(m0-M)+s1*exp(m1-M); 后续每个元素统一以 M,S 归一化.
    float total = sums[0] * expf(maxima[0] - m) + sums[1] * expf(maxima[1] - m);
    out[lane] = expf(float(lane % 8) - m) / total;
    out[32 + lane] = expf(float(lane % 8 + 11) - m) / total;
}
int main() {
    float host[64]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    softmax_merge_stats_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    double s = 0;
    for (int i = 0; i < 64; ++i) s += std::exp(double(i % 8 + 11 * (i / 32) - 18));
    verify::check_indices(64, [&](int i) { return std::abs(host[i] - std::exp(double(i % 8 + 11 * (i / 32) - 18)) / s) < 1e-6; });

    CUDA_CHECK(cudaFree(device));
}
