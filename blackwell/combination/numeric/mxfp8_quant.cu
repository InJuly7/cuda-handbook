/* demo-meta
{
  "id": "blackwell.combination.numeric.mxfp8_quant",
  "title": "MXFP8 block quantization with UE8M0 scale",
  "stage": "blackwell",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_100a",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A group of 32 elements derives an exponent-only upward-rounded scale and uses it to quantize E4M3 values without overflow."
  ],
  "prerequisites": [
    "blackwell.cuda.numeric.e8m0_scale",
    "sm90.combination.numeric.fp8_block_quant"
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

__global__ void mxfp8_quant_kernel(const float* in, float* out) {
    int i = threadIdx.x;
    float x = in[i];
    float m = x;
    for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    unsigned raw = __nv_cvt_float_to_e8m0(m / 448.f, __NV_SATFINITE, cudaRoundPosInf);
    float scale = ldexpf(1.f, int(raw) - 127);
    out[i] = float(__nv_fp8_e4m3(x / scale)) * scale;
    if (i == 0) out[32] = scale;
}
int main() {
    float host[33]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float(i + 1);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    mxfp8_quant_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::require(host[32] == 0.125f);
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - (i + 1)) <= 0.07f * (i + 1); });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
