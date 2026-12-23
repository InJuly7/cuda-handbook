/* demo-meta
{
  "id": "blackwell.cuda.numeric.float2_mul_intrinsic",
  "title": "CUDA packed float2 multiplication",
  "stage": "blackwell",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_100a",
  "learned": false,
  "primitives": [
    "__fmul2_rn"
  ],
  "variants": [],
  "knowledge_points": [
    "The CUDA __fmul2_rn intrinsic computes two FP32 products in one packed operation."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.float2_vector"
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void float2_mul_intrinsic_kernel(const float2* in, float2 b, float* out) {
    int i = threadIdx.x;
    float2 a = in[i], y = __fmul2_rn(a, b);
    out[2 * i] = y.x;
    out[2 * i + 1] = y.y;
}
int main() {
    float host[64]{}, *device = nullptr;
    float2 host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = make_float2(i + 1, i + 2);
    float2* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    float2_mul_intrinsic_kernel<<<1, 32>>>(device_in, make_float2(3, 5), device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return float(i % 2 ? 5 * (i / 2 + 2) : 3 * (i / 2 + 1)); });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
