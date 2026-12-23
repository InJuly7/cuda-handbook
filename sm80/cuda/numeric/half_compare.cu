/* demo-meta
{
  "id": "sm80.cuda.numeric.half_compare",
  "title": "half compare",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__hgt"
  ],
  "variants": [],
  "knowledge_points": [
    "Half comparison yields a boolean."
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
#include <cuda_fp16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void half_compare_kernel(float a, float b, float* out) {
    // __hgt(a, b) 比较两个 half 操作数, 判断 a > b, 返回 bool.
    // hgt = Half Greater Than (half 大于比较), a 为左操作数, b 为右操作数.
    // 2.0 > 1.5, 返回 true, 再由 float(true) 转换为 1.0f.
    // 若 a <= b 或任一操作数为 NaN, 该有序比较返回 false.
    out[threadIdx.x] = float(__hgt(__float2half(a), __float2half(b)));
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half_compare_kernel<<<1, 32>>>(2.0f, 1.5f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1.0f);
    CUDA_CHECK(cudaFree(device));
}
