/* demo-meta
{
  "id": "sm80.combination.numeric.fma_rounding",
  "title": "Fused versus separately rounded operations",
  "stage": "sm80",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "For inputs near one, FMA retains a product residual that a separately rounded multiply discards."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.rounding_modes",
    "sm80.cuda.numeric.fmaf_rn"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ],
  "pmpp_pdf_pages": [
    531,
    532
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

__global__ void fma_rounding_kernel(float a, float b, int* out) {
    // 独立乘法将乘积舍入为 1, FMA 则保留乘积中的微小残差.
    float split = __fadd_rn(__fmul_rn(a, b), -1.0f);
    float fused = __fmaf_rn(a, b, -1.0f);
    out[threadIdx.x] = split == 0 && fused == -0x1p-46f;
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    fma_rounding_kernel<<<1, 32>>>(0x1.000002p0f, 0x1.fffffcp-1f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
