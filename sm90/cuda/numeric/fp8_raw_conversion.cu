/* demo-meta
{
  "id": "sm90.cuda.numeric.fp8_raw_conversion",
  "title": "FP8 raw conversion",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "__nv_cvt_float_to_fp8",
    "__nv_cvt_fp8_to_halfraw"
  ],
  "variants": [],
  "knowledge_points": [
    "Raw FP8 encoding of 1.0 in E4M3 is 0x38; conversion to half preserves the value."
  ],
  "prerequisites": [
    "sm90.cuda.numeric.fp8_conversion"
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
#include <cuda_fp16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void fp8_raw_conversion_kernel(float input, int* out) {
    // __nv_cvt_float_to_fp8(x,saturation,interpretation) 返回原始 8 bit 整数编码.
    // __NV_SATFINITE 表示范围外的数值饱和到同符号的最大有限值, __NV_E4M3 指定 1+4+3 格式.
    // 1.0=1.000(binary)*2^0, 符号 0, 指数 bias+0=7, 尾数 000.
    // E4M3 编码: 0|0111|000 = 0b00111000 = 0x38, 保存到 bits.
    __nv_fp8_storage_t bits = __nv_cvt_float_to_fp8(input, __NV_SATFINITE, __NV_E4M3);
    // __nv_cvt_fp8_to_halfraw(bits,format) 按 E4M3 解码 0x38, 再转为 FP16 的 16 bit 原始编码.
    // FP16 的 1.0: 0|01111|0000000000 = 0x3C00, raw 保存此编码, __half(raw) 将它作为 half 数值使用.
    __half_raw raw = __nv_cvt_fp8_to_halfraw(bits, __NV_E4M3);
    __half value(raw);
    // 最后 __half2float 将 1.0 扩展回 FP32, 同时验证原始 FP8 编码确实是 0x38.
    out[threadIdx.x] = bits == 0x38 && __half2float(value) == 1.0f;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    fp8_raw_conversion_kernel<<<1, 32>>>(1.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
