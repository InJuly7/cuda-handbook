/* demo-meta
{
  "id": "sm80.combination.reduction.stable_softmax",
  "title": "Stable warp softmax",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": true,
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

__global__ void stable_softmax_kernel(const float* in, float* out) {
    int i = threadIdx.x;
    float v = in[i];
    // 32 个 lane 持有一行数据 [1000,1001,...,1007] 重复 4 次, 每个 lane 负责一个元素.
    // softmax(v_i)=exp(v_i)/sum(exp(v_j)), 此处直接 expf(1000) 会得到 Inf.
    // 用 XOR shuffle 先归约整行最大值 m=1007, 5 轮后每个 lane 都持有相同的 m.
    float m = v;
    for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    // 分子和分母同时乘 exp(-m), softmax 数学结果保持不变.
    // lane:        T0      T1      T2     ...   T7
    // v:         1000    1001    1002     ... 1007
    // v-m:         -7      -6      -5     ...    0
    // e:        exp(-7) exp(-6) exp(-5)  ...  exp(0)=1
    // expf 的输入均 <=0, 指数计算不会上溢.
    float e = expf(v - m), s = e;
    for (int d = 16; d; d /= 2) s += __shfl_xor_sync(0xffffffff, s, d);
    // 第二次 XOR 归约把 32 个 e 相加, 得公共分母 s=4*(exp(-7)+...+exp(0)) 约 6.32578.
    // T0 输出 exp(-7)/s 约 0.000144, T7 输出 1/s 约 0.15808, 全行输出之和约为 1.
    out[i] = e / s;
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = 1000 + float(i % 8);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    stable_softmax_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    double sum = 0;
    for (int i = 0; i < 32; ++i) sum += std::exp(double(i % 8 - 7));
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - std::exp(double(i % 8 - 7)) / sum) < 1e-6; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
