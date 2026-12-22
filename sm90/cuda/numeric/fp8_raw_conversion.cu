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

__global__ void fp8_raw_conversion_kernel(int* out) {
    // __nv_cvt_float_to_fp8(x, saturation, interpretation) 返回 8 位编码, __NV_SATFINITE 将溢出饱和到最大有限值.
    // __NV_E4M3 指定 E4M3 格式, 1.0 的编码为 0x38.
    __nv_fp8_storage_t bits = __nv_cvt_float_to_fp8(1.0f, __NV_SATFINITE, __NV_E4M3);
    // __nv_cvt_fp8_to_halfraw(bits, format) 返回 FP16 原始表示, __half(raw) 构造 half 后可转换到 FP32.
    __half_raw raw = __nv_cvt_fp8_to_halfraw(bits, __NV_E4M3);
    __half value(raw);
    out[threadIdx.x] = bits == 0x38 && __half2float(value) == 1.0f;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    fp8_raw_conversion_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
