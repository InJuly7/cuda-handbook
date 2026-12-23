/* demo-meta
{
  "id": "sm80.combination.matrix.online_softmax",
  "title": "Online softmax with weighted values",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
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
    // m = 已处理 score 的最大值
    // s = sum(exp(score_i-m)), 稳定 softmax 分母
    // y = sum(exp(score_i-m)*v_i), 尚未除以分母的加权和
    // 初始尚未处理任何元素: m=-Inf, s=0, y=0.
    float m = -INFINITY, s = 0, y = 0;
    for (int tile = 0; tile < 2; ++tile) {
        float score = scores[tile * 32 + lane];
        float v = values[tile * 32 + lane];
        // tile=0: score=[0,0.125,...,3.875], v=[0,1,2,3,4,0,...], tm=3.875
        // tile=1: score=[2.125,2.25,...,6], v=[1,2,3,4,5,1,...], tm=6
        // XOR shuffle 归约当前块的最大值 tm, 每个 lane 得到相同的 tm.
        float tm = score;
        for (int d = 16; d; d /= 2) tm = fmaxf(tm, __shfl_xor_sync(0xffffffff, tm, d));
        // nm=max(m,tm) 是合并旧数据和当前块后的新最大值, w=exp(score-nm).
        // 同一组 XOR shuffle 步骤分别归约当前块的指数和 ts=sum(w), 加权值和 ty=sum(w*v).
        float nm = fmaxf(m, tm), w = expf(score - nm), ts = w, ty = w * v;
        for (int d = 16; d; d /= 2) {
            ts += __shfl_xor_sync(0xffffffff, ts, d);
            ty += __shfl_xor_sync(0xffffffff, ty, d);
        }
        // 旧项以 m 为基准, 新项以 nm 为基准, 由 exp(score-nm)=exp(score-m)*exp(m-nm) 得缩放因子 old.
        // tile=0: nm=3.875, old=exp(-Inf)=0, 得到 s 约 8.35454, y 约 15.55124.
        // tile=1: nm=6, old=exp(3.875-6)=exp(-2.125), 旧的 s,y 都必须乘该因子.
        // 然后累加当前块的 ts,ty, 得到合并后的 s,y, 同时将 m 更新为 nm.
        float old = expf(m - nm);
        s = s * old + ts;
        y = y * old + ty;
        m = nm;
    }
    // 处理完两块后 s 约 9.35235, y 约 25.76311, 每个 lane 写出相同的 y/s 约 2.75472.
    // 这种递推只需保留 m,s,y, 无需保存已经处理的全部 score 或 softmax 概率.
    out[lane] = y / s;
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
    double s = 0, y = 0;
    for (int t = 0; t < 2; ++t)
        for (int i = 0; i < 32; ++i) {
            double w = std::exp((i + t * 17) / 8.);
            s += w;
            y += w * (i % 5 + t);
        }
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - y / s) < 1e-5; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_scores));
    CUDA_CHECK(cudaFree(device_values));
}
