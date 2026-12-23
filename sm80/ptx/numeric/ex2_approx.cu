/* demo-meta
{
  "id": "sm80.ptx.numeric.ex2_approx",
  "title": "ex2.approx.ftz.f32",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "ex2.approx.ftz.f32"
  ],
  "variants": [],
  "knowledge_points": [
    "The approximate FTZ instruction agrees with a host reference on normal floating-point inputs."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.bitcast"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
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

// ex2.approx.ftz.f32 dst, src: 计算 dst=2^src 的近似值 (2 为底的指数函数).
// .f32 表示单精度, .approx 允许近似计算.
// .ftz (flush-to-zero) 将非规格化数 (0<|x|<2^-126) 的输入或结果置为同符号的零.
// 例如 +2^-149 被当作 +0.0, 计算 2^0 得到 1.0.
// %0=dst, %1=src, "=f" 指定只写的 FP32 输出寄存器, "f" 指定 FP32 输入寄存器.
#define EX2_APPROX_FTZ(dst, src) asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(dst) : "f"(src))
__global__ void ex2_approx_kernel(const float* in, float* out) {
    float x = in[threadIdx.x];
    float result;
    // lane:  T0     T1     T2     T3     T4   (每 5 个 lane 重复)
    // x:     -2     -1      0      1      2
    // 2^x:   0.25   0.5    1.0    2.0    4.0
    // 输入和结果均无非规格化数, host 使用 exp2 参考值验证绝对误差小于 1e-5.
    EX2_APPROX_FTZ(result, x);
    out[threadIdx.x] = result;
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float(i % 5 - 2.0f);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    ex2_approx_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - (std::exp2(float(i % 5) - 2))) < 1e-5f; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
