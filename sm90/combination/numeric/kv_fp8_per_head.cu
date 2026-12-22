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

__global__ void kv_fp8_per_head_kernel(float* out) {
    int i = threadIdx.x;
    float x = float(i + 1);
    // 本例一个 warp 处理一个 head, 输入均为正数, 因此 max 即 absmax; 一般 KV 数据需先取绝对值.
    float m = x;
    for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    // per-head dequant scale=absmax/448, head 内所有元素共用该 scale; T0 额外保存 scale 供反量化.
    float s = m / 448.f;
    out[i] = float(__nv_fp8_e4m3(x / s)) * s;
    if (i == 0) out[32] = s;
}
int main() {
    float host[33]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    kv_fp8_per_head_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - (i + 1)) <= 0.07f * (i + 1); });
    verify::require(std::abs(host[32] - 32.f / 448.f) < 1e-6f);

    CUDA_CHECK(cudaFree(device));
}
