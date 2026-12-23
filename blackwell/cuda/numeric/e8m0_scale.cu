/* demo-meta
{
  "id": "blackwell.cuda.numeric.e8m0_scale",
  "title": "UE8M0 scale rounding",
  "stage": "blackwell",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_100a",
  "learned": false,
  "primitives": [
    "__nv_cvt_float_to_e8m0"
  ],
  "variants": [],
  "knowledge_points": [
    "Positive powers of two encode as exponent-only scales, and round-up maps a non-power-of-two scale to the next power."
  ],
  "prerequisites": [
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

__global__ void e8m0_scale_kernel(const float* in, int* out) {
    int i = threadIdx.x;
    float x = in[i];
    out[2 * i] = __nv_cvt_float_to_e8m0(x, __NV_SATFINITE, cudaRoundPosInf);
    out[2 * i + 1] = __nv_cvt_float_to_e8m0(x * 1.5f, __NV_SATFINITE, cudaRoundPosInf);
}
int main() {
    int host[64]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = std::ldexp(1.f, i % 8 - 4);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    e8m0_scale_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return 123 + i / 2 % 8 + i % 2; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
