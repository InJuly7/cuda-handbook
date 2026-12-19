/* demo-meta
{
  "id": "sm90.combination.reduction.rmsnorm_multi_scale",
  "title": "RMSNorm with two FP8 output scales",
  "stage": "sm90",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_90",
  "learned": false,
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void rmsnorm_multi_scale_kernel(float* out) {
    int i = threadIdx.x;
    float x = i % 2 ? 2.f : -2.f;
    float ss = x * x;
    for (int d = 16; d; d /= 2) ss += __shfl_xor_sync(0xffffffff, ss, d);
    float y = x * rsqrtf(ss / 32.f);
    out[3 * i] = y;
    out[3 * i + 1] = float(__nv_fp8_e4m3(y * 2));
    out[3 * i + 2] = float(__nv_fp8_e4m3(y * 8));
}
int main() {
    float host[96]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    rmsnorm_multi_scale_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        float v = i / 3 % 2 ? 1.f : -1.f;
        return v * (i % 3 == 0 ? 1 : (i % 3 == 1 ? 2 : 8));
    });

    CUDA_CHECK(cudaFree(device));
}
