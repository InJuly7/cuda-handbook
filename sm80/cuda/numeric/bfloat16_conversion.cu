/* demo-meta
{
  "id": "sm80.cuda.numeric.bfloat16_conversion",
  "title": "bfloat16 conversion",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__float2bfloat16",
    "__bfloat162float"
  ],
  "variants": [],
  "knowledge_points": [
    "An exactly representable value survives BF16 conversion."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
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
#include <cuda_bf16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void bfloat16_conversion_kernel(float input, float* out) {
    // BF16 (bfloat16) 是 16 位浮点数, 1 位符号, 8 位指数和 7 位尾数字段.
    // 它保留 FP32 的指数位宽度, 因此数值范围接近 FP32, 但有效精度更低.
    // __float2bfloat16(a): a 为 FP32 值, 返回按最近偶数舍入的 __nv_bfloat16.
    // __bfloat162float(h): 将 BF16 值精确扩展为 FP32.
    // 1.5 可以精确表示, 来回转换后仍为 1.5.
    out[threadIdx.x] = __bfloat162float(__float2bfloat16(input));
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    bfloat16_conversion_kernel<<<1, 32>>>(1.5f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1.5f);
    CUDA_CHECK(cudaFree(device));
}
