/* demo-meta
{
  "id": "sm80.cuda.numeric.low_precision_bitcast",
  "title": "FP16/BF16 bit reinterpretation",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__ushort_as_half",
    "__half_as_ushort",
    "__bfloat16_as_ushort"
  ],
  "variants": [],
  "knowledge_points": [
    "Raw half and BF16 bit patterns preserve their encodings through reinterpretation."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.half_conversion",
    "sm80.cuda.numeric.bfloat16_conversion"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void low_precision_bitcast_kernel(unsigned* out) {
    // 原始 16 位编码可以解释为 half 或 BF16, 保留其位模式.
    __half h = __ushort_as_half(0x3c00);
    __nv_bfloat16 b = __float2bfloat16_rn(1.0f);
    out[2 * threadIdx.x] = __half_as_ushort(h);
    out[2 * threadIdx.x + 1] = __bfloat16_as_ushort(b);
}
int main() {
    unsigned host[64]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    low_precision_bitcast_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i % 2 ? 0x3f80u : 0x3c00u; });

    CUDA_CHECK(cudaFree(device));
}
