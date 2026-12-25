/* demo-meta
{
  "id": "sm90.combination.numeric.fused_silu_fp8",
  "title": "Fused SiLU, multiply and scaled FP8 output",
  "stage": "sm90",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_90",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Gate, up projection, and output scaling are applied in registers before FP8 conversion."
  ],
  "prerequisites": [
    "sm80.combination.numeric.silu_gate",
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

__global__ void fused_silu_fp8_kernel(const float* in, float* out) {
    int i = threadIdx.x;
    float gate = in[i], up = in[32 + i];
    // 一个 warp 处理 32 对输入. Ti 读取前半段的 in[i] 和后半段的 in[32+i], 将量化后解码的值写入 out[i].
    // SiLU(gate)=gate * sigmoid(gate) = gate/(1 + exp(-gate)), 再乘 up (门控乘法) 和 量化乘数 2.
    // 例如 T6: gate=(6-4)/2=1, up=6%3+1=1, 结果为 2/(1+exp(-1)) 约 1.46212.
    // 该结果转换为 E4M3 时舍入为 1.5,
    // 此处直接在同一个 kernel 中完成计算和量化, 不写中间数组.
    // float(q) 将 FP8 转回 float, 保留量化前乘的因子 2. host 按量化后的尺度比较 FP8 误差.
    __nv_fp8_e4m3 q((gate / (1 + expf(-gate)) * up) * 2);
    out[i] = float(q);
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i < 32 ? float(i % 8 - 4) / 2 : float((i - 32) % 3 + 1);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fused_silu_fp8_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        float gate = float(i % 8 - 4) / 2, up = float(i % 3 + 1);
        float ref = gate / (1 + std::exp(-gate)) * up * 2;
        return std::abs(host[i] - ref) <= 0.08f * std::abs(ref) + 0.01f;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
