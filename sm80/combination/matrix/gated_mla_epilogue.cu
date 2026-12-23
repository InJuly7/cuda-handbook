/* demo-meta
{
  "id": "sm80.combination.matrix.gated_mla_epilogue",
  "title": "Sigmoid gate over GEMM output",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A learned projection produces a sigmoid gate applied to an independent activation before BF16 output conversion."
  ],
  "prerequisites": [
    "sm80.combination.numeric.activation_functions",
    "sm80.cuda.numeric.bfloat16_conversion"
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
#include <cuda_bf16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void gated_mla_epilogue_kernel(const float* in, float* out) {
    int i = threadIdx.x;
    float a = in[i], g = in[32 + i];
    // 将独立激活 a 乘以 sigmoid(g), 最后将结果舍入为 BF16.
    out[i] = __bfloat162float(__float2bfloat16(a / (1.f + expf(-g))));
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i < 32 ? float(i % 7 - 3) : float((i - 32) % 5 - 2);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    gated_mla_epilogue_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        float v = (i % 7 - 3) / (1 + std::exp(float(2 - i % 5)));
        return std::abs(host[i] - v) < 0.01f;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
