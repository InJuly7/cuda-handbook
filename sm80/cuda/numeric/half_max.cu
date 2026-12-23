/* demo-meta
{
  "id": "sm80.cuda.numeric.half_max",
  "title": "half max",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__hmax"
  ],
  "variants": [],
  "knowledge_points": [
    "Half maximum selects the larger finite operand."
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

__global__ void half_max_kernel(float a, float b, float* out) {
    // __hmax(a, b) 比较两个 half 操作数, 返回较大的 half 值.
    // a 和 b 为候选值, 分别取 1.5 和 2.0.
    // 当仅有一项为 NaN 时返回另一个值, 此处演示两个有限数的比较.
    // max(1.5, 2.0) = 2.0, 通过 __half2float 输出 FP32 结果.
    out[threadIdx.x] = __half2float(__hmax(__float2half(a), __float2half(b)));
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half_max_kernel<<<1, 32>>>(1.5f, 2.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 2.0f);
    CUDA_CHECK(cudaFree(device));
}
