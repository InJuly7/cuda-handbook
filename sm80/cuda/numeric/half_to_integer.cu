/* demo-meta
{
  "id": "sm80.cuda.numeric.half_to_integer",
  "title": "half to integer",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__half2int_rz",
    "__int2half_rn"
  ],
  "variants": [],
  "knowledge_points": [
    "Round toward zero truncates a negative fractional half.",
    "Integer-to-half conversion rounds to nearest; 2 is represented exactly."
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

// _rz 向零舍入, 因此 -2.75 变为 -2, _rn 将整数按 nearest-even 转换为 half.
__global__ void half_to_integer_kernel(float* out) { out[threadIdx.x] = float(__half2int_rz(__float2half(-2.75f))) + __half2float(__int2half_rn(2)); }

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    half_to_integer_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0.0f);
    CUDA_CHECK(cudaFree(device));
}
