/* demo-meta
{
  "id": "sm90.combination.matrix.attention_fp8_scales",
  "title": "FP8 attention per-token QK and per-head V scales",
  "stage": "sm90",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_90",
  "learned": false,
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void attention_fp8_scales_kernel(float* out) {
    int lane = threadIdx.x;
    float q = float(__nv_fp8_e4m3(2.f)), k = float(__nv_fp8_e4m3(float(lane % 4 + 1)));
    // q_real=q_fp8*s_q, k_real=k_fp8*s_k; 在 softmax 前对 QK 乘积应用两侧 scale.
    // 这里 Q scale=0.5, K scale 按 token 取 0.25 或 0.5.
    float score = q * k * .5f * (lane % 2 ? .25f : .5f);
    float m = score;
    for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    // 用 score 的全行最大值稳定 softmax, V 按 head 共用反量化 scale=2, 加权值和与指数和独立归约.
    float s = expf(score - m), y = s * float(__nv_fp8_e4m3(float(lane % 3 + 1))) * 2;
    for (int d = 16; d; d /= 2) {
        s += __shfl_xor_sync(0xffffffff, s, d);
        y += __shfl_xor_sync(0xffffffff, y, d);
    }
    out[lane] = y / s;
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    attention_fp8_scales_kernel<<<1, 32>>>(device);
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
}
