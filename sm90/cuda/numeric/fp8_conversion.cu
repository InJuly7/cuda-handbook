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

__global__ void fp8_conversion_kernel(int* out) {
    // E4M3 为 1 sign + 4 exponent + 3 mantissa, 最大有限值 448; E5M2 为 1+5+2, 最大有限值 57344.
    // 构造函数从 FP32 舍入为 FP8 (饱和到有限值), float(obj) 将保存的值扩展回 FP32.
    __nv_fp8_e4m3 a(1.5f);
    __nv_fp8_e5m2 b(2.0f);
    out[threadIdx.x] = float(a) == 1.5f && float(b) == 2.0f;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    fp8_conversion_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
