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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void fma_rounding_kernel(int* out) {
    float a = 0x1.000002p0f, b = 0x1.fffffcp-1f;
    float split = __fadd_rn(__fmul_rn(a, b), -1.0f);
    float fused = __fmaf_rn(a, b, -1.0f);
    out[threadIdx.x] = split == 0 && fused == -0x1p-46f;
}
int main() {
    int host[32]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    fma_rounding_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    check(cudaFree(device));
}
