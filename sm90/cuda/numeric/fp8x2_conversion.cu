/* demo-meta
{
  "id": "sm90.cuda.numeric.fp8x2_conversion",
  "title": "Packed FP8 conversion",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "__nv_cvt_float2_to_fp8x2"
  ],
  "variants": [],
  "knowledge_points": [
    "Two E4M3 values are packed into a 16-bit result."
  ],
  "prerequisites": [
    "sm90.cuda.numeric.fp8_raw_conversion"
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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
#include <cuda_fp8.h>

__global__ void fp8x2_conversion_kernel(unsigned* out) {
    auto bits = __nv_cvt_float2_to_fp8x2(make_float2(1.0f, 2.0f), __NV_SATFINITE, __NV_E4M3);
    out[threadIdx.x] = bits;
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    fp8x2_conversion_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0x4038u);
    check(cudaFree(device));
}
