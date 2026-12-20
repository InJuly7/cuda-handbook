/* demo-meta
{
  "id": "sm80.cuda.numeric.half2_max",
  "title": "half2 max",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__hmax2"
  ],
  "variants": [],
  "knowledge_points": [
    "Packed half2 maximum is componentwise."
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

__global__ void half2_max_kernel(float* out) {
    // __hmax2(a, b) 比较两个 half2 操作数的对应分量, 分别返回较大的 half 值.
    // __float22half2_rn 将两个 float2 的分量分别舍入为 half2.
    // 本例 a = (1.0, 3.0), b = (2.0, 1.0), 逐分量比较得到 (2.0, 3.0).
    // __half22float2 将结果转换为 float2, .y 取第二个分量 3.0.
    out[threadIdx.x] = __half22float2(__hmax2(__float22half2_rn(make_float2(1.0f, 3.0f)), __float22half2_rn(make_float2(2.0f, 1.0f)))).y;
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half2_max_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 3.0f);
    CUDA_CHECK(cudaFree(device));
}
