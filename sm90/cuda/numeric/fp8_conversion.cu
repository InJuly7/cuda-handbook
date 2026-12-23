/* demo-meta
{
  "id": "sm90.cuda.numeric.fp8_conversion",
  "title": "FP8 conversion",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "__nv_fp8_e4m3",
    "__nv_fp8_e5m2"
  ],
  "variants": [],
  "knowledge_points": [
    "Finite exactly representable numbers survive E4M3 and E5M2 conversions."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.half_conversion"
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

__global__ void fp8_conversion_kernel(float x, float y, int* out) {
    // 两种 FP8 都占 8 bit, S=符号位, E=带偏置指数, M=显式尾数位.
    // E4M3: S|EEEE|MMM, 指数 bias=7,  最大有限值 448,   1.5=1.1(binary)*2^0 -> 0|0111|100=0x3C.
    // E5M2: S|EEEEE|MM, 指数 bias=15, 最大有限值 57344, 2.0=1.0(binary)*2^1 -> 0|10000|00=0x40.
    // 构造函数将 FP32 按最近偶数舍入为 FP8, 范围外的有限值使用同符号最大有限值饱和.
    // float(obj) 解码 FP8 并扩展为 FP32, 本例两种输入均可精确表示, 因此转回原值.
    __nv_fp8_e4m3 a(x);
    __nv_fp8_e5m2 b(y);
    out[threadIdx.x] = float(a) == 1.5f && float(b) == 2.0f;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    fp8_conversion_kernel<<<1, 32>>>(1.5f, 2.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
