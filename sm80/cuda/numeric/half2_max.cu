/* demo-meta
{
  "id": "sm80.cuda.numeric.half2_max",
  "title": "half2 max",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__hmax2"
  ],
  "variants": [],
  "knowledge_points": [
    "Packed half2 maximum independently selects the larger x and y components, and both results are verified."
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

__global__ void half2_max_kernel(half2 a, half2 b, float2* out) {
    // __hmax2(a, b) 分别比较两个对应分量, 返回各自的较大值.
    // maximum.x = max(a.x, b.x) = max(1.0, 2.0) = 2.0.
    // maximum.y = max(a.y, b.y) = max(3.0, 1.0) = 3.0.
    half2 maximum = __hmax2(a, b);
    out[threadIdx.x].x = __half2float(maximum.x);
    out[threadIdx.x].y = __half2float(maximum.y);
}

int main() {
    float2* device = nullptr;
    float2 host[32]{};
    // half2 由两个 FP16 分量 x 和 y 组成, 共 32 位.
    // 直接初始化 a.x = 1.0, a.y = 3.0.
    half2 a{__float2half(1.0f), __float2half(3.0f)};

    // 空列表初始化 b 后, 分别给 x 和 y 赋值.
    half2 b{};
    b.x = __float2half(2.0f);
    b.y = __float2half(1.0f);
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half2_max_kernel<<<1, 32>>>(a, b, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_of(host, [](const float2& value) { return value.x == 2.0f && value.y == 3.0f; });
    CUDA_CHECK(cudaFree(device));
}
