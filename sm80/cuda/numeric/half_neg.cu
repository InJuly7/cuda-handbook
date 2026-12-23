/* demo-meta
{
  "id": "sm80.cuda.numeric.half_neg",
  "title": "half neg",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__hneg"
  ],
  "variants": [],
  "knowledge_points": [
    "Half negation changes the sign."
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

__global__ void half_neg_kernel(float input, float* out) {
    // __hneg(a) 接收一个 half 操作数, 返回其相反数 -a, 类型仍为 half.
    // a: 待取负的值. __float2half(1.5f) 将 FP32 的 1.5 转为 half.
    // 取负得到 half -1.5, 再由 __half2float 扩展为 FP32.
    // 取负改变符号, 数值大小保持不变.
    out[threadIdx.x] = __half2float(__hneg(__float2half(input)));
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half_neg_kernel<<<1, 32>>>(1.5f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, -1.5f);
    CUDA_CHECK(cudaFree(device));
}
