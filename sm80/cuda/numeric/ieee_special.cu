/* demo-meta
{
  "id": "sm80.cuda.numeric.ieee_special",
  "title": "Floating-point special values",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "isinf",
    "isnan"
  ],
  "variants": [],
  "knowledge_points": [
    "CUDA FP32 supports signed zero, infinity, quiet NaN and subnormal values with default non-FTZ compilation."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.bitcast"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ],
  "pmpp_pdf_pages": [
    525,
    531
  ]
}
*/

#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
#include <cmath>

__global__ void demo(int* out) {
    float tiny = __uint_as_float(1u);
    float inf = __uint_as_float(0x7f800000u);
    float nan = __uint_as_float(0x7fc00000u);
    out[threadIdx.x] =
        tiny > 0 && __float_as_uint(tiny) == 1u && isinf(inf) && isnan(nan) && __float_as_uint(-0.0f) == 0x80000000u;
}
int main() {
    int host[32]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i)
        assert(host[i] == 1);
    check(cudaFree(device));
}
