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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void double_precision_kernel(int* out) {
    float f = __fadd_rn(1.0f, 0x1p-30f);
    double d = __dadd_rn(1.0, 0x1p-30);
    out[threadIdx.x] = f == 1.0f && d > 1.0 && d - 1.0 == 0x1p-30;
}
int main() {
    int host[32]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    double_precision_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    check(cudaFree(device));
}
