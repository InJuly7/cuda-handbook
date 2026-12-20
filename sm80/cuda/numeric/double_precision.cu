/* demo-meta
{
  "id": "sm80.cuda.numeric.double_precision",
  "title": "Double precision and FP32 spacing",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__dadd_rn"
  ],
  "variants": [],
  "knowledge_points": [
    "1+2^-30 is indistinguishable from 1 in FP32 and exactly representable in FP64."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.rounding_modes"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ],
  "pmpp_pdf_pages": [
    514,
    523,
    531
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

__global__ void double_precision_kernel(int* out) {
    // 在 1 附近 2^-30 小于 FP32 的半个 ULP, 但可以在 FP64 中保留.
    float f = __fadd_rn(1.0f, 0x1p-30f);
    double d = __dadd_rn(1.0, 0x1p-30);
    out[threadIdx.x] = f == 1.0f && d > 1.0 && d - 1.0 == 0x1p-30;
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    double_precision_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
