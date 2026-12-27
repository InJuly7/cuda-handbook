/* demo-meta
{
  "id": "sm90.combination.matrix.attention_fp8_scales",
  "title": "FP8 attention per-token QK and per-head V scales",
  "stage": "sm90",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_90",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "QK dot products are corrected by independent token scales before stable softmax; V uses its separate head scale."
  ],
  "prerequisites": [
    "sm90.combination.numeric.kv_fp8_per_head",
    "sm80.combination.matrix.online_softmax"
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

__global__ void
attention_fp8_scales_kernel(const float* key, const float* value, const float* scale_K, float query, float scale_Q, float scale_V, float* out) {
    int lane = threadIdx.x;
    float q = float(__nv_fp8_e4m3(query)), k = float(__nv_fp8_e4m3(key[lane]));
    // 一个 warp 模拟一个 query 与 32 个 token 的标量 attention, 每个 lane 对应一个 token.
    // q_real=q_fp8*s_q, k_real=k_fp8*s_k, score=q_fp8*k_fp8*s_q*s_k, softmax 前恢复真实 score 尺度.
    // lane:        T0    T1    T2    T3     (每 4 个 lane 重复)
    // q_fp8:        2     2     2     2
    // k_fp8:        1     2     3     4
    // s_q:         0.5   0.5   0.5   0.5
    // s_k:         0.5   0.25  0.5   0.25
    // score:       0.5   0.5   1.5   1.0
    float score = q * k * scale_Q * scale_K[lane];
    float m = score;
    for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    // 归约得到最大 score=1.5, 每个 lane 计算 w=exp(score-1.5), 以避免指数溢出.
    // v_fp8=lane%3+1, V 的反量化尺度为 2, 因此实际 V=[2,4,6,2,...].
    // 每个 lane 计算 s=w, y=w*v_real; XOR shuffle 分别求整行分母和加权和.
    // 最终 y/s 是完整的 sum(softmax(score_i)*v_real_i), 所有 lane 得到相同结果 (约 3.93526).
    // 例如 T2 的 score=2*3*0.5*0.5=1.5 恰好等于最大值, 初始权重为 1, 对分母贡献 1, 对分子贡献 1*3*2=6.
    float s = expf(score - m);
    float y = s * float(__nv_fp8_e4m3(value[lane])) * scale_V;
    for (int d = 16; d; d /= 2) {
        s += __shfl_xor_sync(0xffffffff, s, d);
        y += __shfl_xor_sync(0xffffffff, y, d);
    }
    out[lane] = y / s;
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_key[32];
    for (int i = 0; i < 32; ++i) host_key[i] = i % 4 + 1;
    float* device_key = nullptr;
    CUDA_CHECK(cudaMalloc(&device_key, sizeof(host_key)));
    CUDA_CHECK(cudaMemcpy(device_key, host_key, sizeof(host_key), cudaMemcpyHostToDevice));
    float host_value[32];
    for (int i = 0; i < 32; ++i) host_value[i] = i % 3 + 1;
    float* device_value = nullptr;
    CUDA_CHECK(cudaMalloc(&device_value, sizeof(host_value)));
    CUDA_CHECK(cudaMemcpy(device_value, host_value, sizeof(host_value), cudaMemcpyHostToDevice));
    float host_scale_K[32];
    for (int i = 0; i < 32; ++i) host_scale_K[i] = i % 2 ? .25f : .5f;
    float* device_scale_K = nullptr;
    CUDA_CHECK(cudaMalloc(&device_scale_K, sizeof(host_scale_K)));
    CUDA_CHECK(cudaMemcpy(device_scale_K, host_scale_K, sizeof(host_scale_K), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    attention_fp8_scales_kernel<<<1, 32>>>(device_key, device_value, device_scale_K, 2.f, .5f, 2.f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    double s = 0, y = 0;
    for (int i = 0; i < 32; ++i) {
        double w = std::exp((i % 4 + 1) * (i % 2 ? .25 : .5));
        s += w;
        y += w * (i % 3 + 1) * 2;
    }
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - y / s) < 1e-5; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_key));
    CUDA_CHECK(cudaFree(device_value));
    CUDA_CHECK(cudaFree(device_scale_K));
}
