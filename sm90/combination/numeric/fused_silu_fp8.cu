/* demo-meta
{
  "id": "sm90.combination.numeric.fused_silu_fp8",
  "title": "Fused SiLU, multiply and scaled FP8 output",
  "stage": "sm90",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_90",
  "learned": false,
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void fused_silu_fp8_kernel(float* out) {
    int i = threadIdx.x;
    float gate = float(i % 8 - 4) / 2, up = float(i % 3 + 1);
    // 融合 SiLU(gate)=gate/(1+exp(-gate)), 再乘 up 和量化乘数 2, 最后只舍入一次为 FP8.
    // 结果转回 FP32 用于误差验证, 这里保留的是量化域的数值.
    __nv_fp8_e4m3 q((gate / (1 + expf(-gate)) * up) * 2);
    out[i] = float(q);
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fused_silu_fp8_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        float gate = float(i % 8 - 4) / 2, up = float(i % 3 + 1);
        float ref = gate / (1 + std::exp(-gate)) * up * 2;
        return std::abs(host[i] - ref) <= 0.08f * std::abs(ref) + 0.01f;
    });

    CUDA_CHECK(cudaFree(device));
}
