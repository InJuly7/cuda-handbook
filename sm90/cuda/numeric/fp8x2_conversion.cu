/* demo-meta
{
  "id": "sm90.cuda.numeric.fp8x2_conversion",
  "title": "Packed FP8 conversion",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "__nv_cvt_float2_to_fp8x2"
  ],
  "variants": [],
  "knowledge_points": [
    "Two E4M3 values are packed into a 16-bit result."
  ],
  "prerequisites": [
    "sm90.cuda.numeric.fp8_raw_conversion"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_fp8.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void fp8x2_conversion_kernel(unsigned* out) {
    // __nv_cvt_float2_to_fp8x2(float2, saturation, format) 将 x/y 分别转换并打包到 16 位返回值的低/高字节.
    // E4M3 的 1.0=0x38, 2.0=0x40, 因此结果为 0x4038.
    auto bits = __nv_cvt_float2_to_fp8x2(make_float2(1.0f, 2.0f), __NV_SATFINITE, __NV_E4M3);
    out[threadIdx.x] = bits;
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    fp8x2_conversion_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0x4038u);
    CUDA_CHECK(cudaFree(device));
}
