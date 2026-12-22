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

__global__ void attention_splitk_combine_kernel(float* out) {
    int i = threadIdx.x;
    // 每个 split 产出局部最大值 m_j, 局部指数和 s_j 和已归一化的输出向量 y_j.
    float m0 = 2, m1 = 5, s0 = 3, s1 = 4;
    // 先将各 split 的指数和调整到同一个最大值基准, 再合并已经归一化的输出向量.
    // 全局 M=max(m0,m1)=5; w_j=s_j*exp(m_j-M) 表示各 split 在全局 softmax 分母中的贡献.
    float w0 = s0 * expf(m0 - m1), w1 = s1;
    float y0 = float(i), y1 = float(i + 8);
    out[i] = (w0 * y0 + w1 * y1) / (w0 + w1);
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    attention_splitk_combine_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        double w0 = 3 * std::exp(-3.);
        return std::abs(host[i] - (w0 * i + 4 * (i + 8)) / (w0 + 4)) < 1e-5;
    });

    CUDA_CHECK(cudaFree(device));
}
