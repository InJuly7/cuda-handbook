/* demo-meta
{
  "id": "sm90.combination.reduction.rmsnorm_multi_scale",
  "title": "RMSNorm with two FP8 output scales",
  "stage": "sm90",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_90",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "One FP32 normalized value is reused for two distinct FP8 quantization scales."
  ],
  "prerequisites": [
    "sm80.combination.reduction.rmsnorm",
    "sm90.cuda.numeric.fp8_conversion"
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

__global__ void rmsnorm_multi_scale_kernel(const float* in, float* out) {
    int i = threadIdx.x;
    float x = in[i];
    // 32 个 lane 的输入为 [-2,+2,-2,+2,...], 每个 lane 先计算平方 4, 5 轮 XOR shuffle 求得整行平方和 128.
    float ss = x * x;
    for (int d = 16; d; d /= 2) ss += __shfl_xor_sync(0xffffffff, ss, d);
    // mean(x^2)=128/32=4, RMS=sqrt(4)=2, rsqrtf 返回 1/2; 因此 y 为 [-1,+1,...].
    float y = x * rsqrtf(ss / 32.f);
    // 同一个 y 同时用于 FP32 输出和两种 FP8 量化尺度, 这样归约和归一化只需执行一次.
    // Ti 从 out[3*i] 开始连续写 3 项. 例如 T1 写 out[3..5]=[1,2,8].
    // lane  | y   | FP8(y*2) | FP8(y*8)
    // T0    | -1  |    -2    |    -8
    // T1    | +1  |    +2    |    +8
    // 后两项仍为量化域值, 反量化时分别除以 2 和 8. 这些数值均能用 E4M3 精确表示.
    out[3 * i] = y;
    out[3 * i + 1] = float(__nv_fp8_e4m3(y * 2));
    out[3 * i + 2] = float(__nv_fp8_e4m3(y * 8));
}
int main() {
    float host[96]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i % 2 ? 2.f : -2.f;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    rmsnorm_multi_scale_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        float v = i / 3 % 2 ? 1.f : -1.f;
        return v * (i % 3 == 0 ? 1 : (i % 3 == 1 ? 2 : 8));
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
