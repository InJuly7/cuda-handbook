/* demo-meta
{
  "id": "sm90.cuda.numeric.fp8x2_conversion",
  "title": "Packed FP8 conversion",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_90",
  "learned": true,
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

__global__ void fp8x2_conversion_kernel(float2 input, unsigned* out) {
    // __nv_cvt_float2_to_fp8x2(float2,saturation,format) 分别将两个 FP32 元素量化为 FP8.
    // __NV_E4M3 指定格式,
    // __NV_SATFINITE 表示范围外的值饱和到同符号最大有限值.
    // float2 分量:        y=2.0         x=1.0
    // E4M3 编码:          0x40          0x38
    // 返回值 bit:          15..8         7..0
    // 16 bit packed:      01000000      00111000 = 0x4038
    // bits 共 16 位. 低 8 位保存 x, 高 8 位保存 y. 两个编码和打包顺序都正确时输出 1.
    auto bits = __nv_cvt_float2_to_fp8x2(input, __NV_SATFINITE, __NV_E4M3);
    unsigned x = bits & 0xFFu;
    unsigned y = bits >> 8;
    out[threadIdx.x] = x == 0x38u && y == 0x40u;
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    fp8x2_conversion_kernel<<<1, 32>>>(make_float2(1.0f, 2.0f), device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1u);
    CUDA_CHECK(cudaFree(device));
}
