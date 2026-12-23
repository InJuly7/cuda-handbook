/* demo-meta
{
  "id": "sm80.cuda.numeric.double_precision",
  "title": "Double precision and FP32 spacing",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__dadd_rn"
  ],
  "variants": [],
  "knowledge_points": [
    "1+2^-30 is indistinguishable from 1 in FP32 and exactly representable in FP64."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.rounding_modes"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ],
  "pmpp_pdf_pages": [
    514,
    523,
    531
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void double_precision_kernel(double a, double b, int* out) {
    // 0x1p-30 是十六进制浮点常量, 表示 1*2^-30.
    // FP32 有 24 位有效二进制精度, 1.0f 上方的下一个可表示数是 1+2^-23.
    // 2^-30 比这段间距的一半 (2^-24) 还小; 舍入到最近可表示数后 f=1.0f.
    // __fadd_rn 和 __dadd_rn 的 rn 均表示舍入到最近值, 距离相等时取最低有效位为偶数的结果.
    float f = __fadd_rn(float(a), float(b));
    // FP64 有 53 位有效二进制精度, 1.0 上方相邻数的间距为 2^-52.
    // 2^-30 是该间距的 2^22 倍, 所以 d=1+2^-30 可以精确表示, d-1=2^-30.
    double d = __dadd_rn(a, b);
    out[threadIdx.x] = f == 1.0f && d > 1.0 && d - 1.0 == 0x1p-30;
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    double_precision_kernel<<<1, 32>>>(1.0, 0x1p-30, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
