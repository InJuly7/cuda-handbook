/* demo-meta
{
  "id": "sm80.cuda.numeric.half_min",
  "title": "half min",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__hmin"
  ],
  "variants": [],
  "knowledge_points": [
    "Half minimum selects the smaller finite operand."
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

__global__ void half_min_kernel(float* out) {
    // __hmin(a, b) 比较两个 half 操作数, 返回较小的 half 值.
    // a 和 b 为候选值, 本例为 1.5 和 2.0.
    // 当仅有一项为 NaN 时返回另一个值, 此处演示两个有限数的比较.
    // 本例 min(1.5, 2.0) = 1.5, 通过 __half2float 输出 FP32 结果.
    out[threadIdx.x] = __half2float(__hmin(__float2half(1.5f), __float2half(2.0f)));
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half_min_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1.5f);
    CUDA_CHECK(cudaFree(device));
}
