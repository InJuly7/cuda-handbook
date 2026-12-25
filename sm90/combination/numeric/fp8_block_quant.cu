/* demo-meta
{
  "id": "sm90.combination.numeric.fp8_block_quant",
  "title": "Half-warp FP8 block quantization",
  "stage": "sm90",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_90",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Independent half-warps derive FP8 E4M3 scale from maximum magnitude and reconstruct their values."
  ],
  "prerequisites": [
    "sm90.cuda.numeric.fp8_conversion",
    "sm80.combination.warp.half_warp_max"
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

// CUDA_CHECK(call): 检查 CUDA Runtime API 调用结果.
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

__global__ void fp8_block_quant_kernel(const float* in, float* out) {
    int i = threadIdx.x;
    float x = in[i];
    float a = fabsf(x);
    // 32 个 lane 分为两个独立的量化块:
    // T0..15:  x=[1,2,...,16], 绝对值最大值 absmax=16
    // T16..31: x=[2,4,...,32], 绝对值最大值 absmax=32
    // __shfl_xor_sync 的 width=16 限定在各自 16 lane 子组, 4 轮 XOR max 得到组内共享的 absmax.
    for (int delta = 8; delta; delta /= 2) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, delta, 16));
    // E4M3 最大有限值 448, 反量化 scale=absmax/448, 因此组内最大值量化后正好映射到 448.
    // 量化: q=FP8(x/scale), 反量化: x_hat=float(q)*scale.
    // 例如 T0 在 4 轮中依次与 T8, T4, T2, T1 交换局部最大值, 得到 9, 13, 15, 16.
    // group0 scale=16/448=1/28,
    // group1 scale=32/448=1/14.
    // 例如 T2 x=3: x/scale=84, E4M3 最近偶数舍入为 80, 反量化约 2.85714, 允许量化误差.
    // T18 x=6: x/scale 同样为 84, 但反量化约 5.71429.
    // 若 absmax=0, 实际量化器需避免除零.
    float scale = a / 448.f;
    __nv_fp8_e4m3 q(x / scale);
    out[i] = float(q) * scale;
    // 每组第一个 lane 保存反量化 scale 到 out[32] 或 out[33], 其余位置保存反量化后的数据.
    if (i % 16 == 0) out[32 + i / 16] = scale;
}
int main() {
    float host[34]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = (i % 16 + 1) * (i < 16 ? 1.f : 2.f);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fp8_block_quant_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        float x = (i % 16 + 1) * (i < 16 ? 1.f : 2.f);
        return std::abs(host[i] - x) <= x * 0.07f;
    });
    verify::check_indices(2, [&](int i) { return std::abs(host[32 + i] - 16 * (i + 1) / 448.f) < 1e-6f; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
