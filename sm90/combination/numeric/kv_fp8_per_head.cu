/* demo-meta
{
  "id": "sm90.combination.numeric.kv_fp8_per_head",
  "title": "Per-head FP8 KV-cache scaling",
  "stage": "sm90",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_90",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A warp computes head-wide max magnitude and saves a scale alongside its FP8 cache values."
  ],
  "prerequisites": [
    "sm90.combination.numeric.fp8_block_quant",
    "sm80.combination.memory.paged_kv_cache"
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

__global__ void kv_fp8_per_head_kernel(const float* in, float* out) {
    int i = threadIdx.x;
    float x = in[i];
    // 一个 warp 模拟 KV cache 的一个 head (32 个标量), x=[1,2,...,32].
    // 输入均为正数, 因此 5 轮 XOR max 归约得到 max=absmax=32, 所有 lane 持有同一最大值.
    // 实际含负数的 KV 数据需先使用 fabsf, 以获得绝对值最大值.
    float m = x;
    for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    // per-head 反量化 scale=absmax/448=32/448=1/14, 同一 head 所有元素共用该尺度.
    // 量化 q=E4M3(x/scale), 反量化 x_hat=float(q)*scale.
    // 例如 T0: x=1 -> q=14 -> x_hat=1; T31: x=32 -> q=448 -> x_hat=32.
    // 不能精确表示的中间值会产生舍入误差, host 检查相对误差不超过 7%.
    float s = m / 448.f;
    out[i] = float(__nv_fp8_e4m3(x / s)) * s;
    // T0 额外保存反量化所需的 scale, out[0..31] 保存反量化结果, out[32] 保存尺度.
    if (i == 0) out[32] = s;
}
int main() {
    float host[33]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float(i + 1);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    kv_fp8_per_head_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - (i + 1)) <= 0.07f * (i + 1); });
    verify::require(std::abs(host[32] - 32.f / 448.f) < 1e-6f);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
