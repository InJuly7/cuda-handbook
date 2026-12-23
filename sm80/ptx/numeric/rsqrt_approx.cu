/* demo-meta
{
  "id": "sm80.ptx.numeric.rsqrt_approx",
  "title": "rsqrt.approx.ftz.f32",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "rsqrt.approx.ftz.f32"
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

// rsqrt.approx.ftz.f32 dst, src: 计算 dst=1/sqrt(src) 的近似值 (平方根的倒数).
// .f32 表示单精度, .approx 允许近似计算.
// .ftz (flush-to-zero) 将非规格化数 (0<|x|<2^-126) 的输入或结果置为同符号的零.
// 例如 +2^-148 被当作 +0.0, 计算 1/sqrt(+0.0) 得到 +Inf.
// %0=dst, %1=src, "=f" 指定只写的 FP32 输出寄存器, "f" 指定 FP32 输入寄存器.
#define RSQRT_APPROX_FTZ(dst, src) asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(dst) : "f"(src))
__global__ void rsqrt_approx_kernel(const float* in, float* out) {
    float x = in[threadIdx.x];
    float result;
    // lane:       T0   T1   T2    T3     T4     (每 5 个 lane 重复)
    // x=1<<(2*k):  1    4   16    64    256
    // sqrt(x):     1    2    4     8     16
    // 1/sqrt(x):  1.0  0.5  0.25  0.125  0.0625
    // k=threadIdx.x%5, 本例无非规格化数, host 验证与 1/(1<<k) 的绝对误差小于 1e-5.
    RSQRT_APPROX_FTZ(result, x);
    out[threadIdx.x] = result;
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float(1 << (2 * (i % 5)));
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    rsqrt_approx_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - (1.0f / (1 << (i % 5)))) < 1e-5f; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
