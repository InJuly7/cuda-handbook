/* demo-meta
{
  "id": "sm90.combination.matrix.fp8_per_tensor_gemm",
  "title": "Per-tensor scaled FP8 GEMM epilogue",
  "stage": "sm90",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_90",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A single product of tensor scales corrects the accumulated FP8 dot product before BF16 output conversion."
  ],
  "prerequisites": [
    "sm90.cuda.numeric.fp8_conversion",
    "sm80.combination.matrix.splitk_reduce"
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
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void fp8_per_tensor_gemm_kernel(float* out) {
    int i = threadIdx.x, r = i / 8, col = i % 8;
    float sum = 0;
    for (int k = 0; k < 4; ++k) {
        float a = float(__nv_fp8_e4m3(float(r + k + 1)));
        float b = float(__nv_fp8_e4m3(float(col % 4 + k + 1)));
        sum += a * b;
    }
    out[i] = __bfloat162float(__float2bfloat16(sum * .5f * .25f));
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fp8_per_tensor_gemm_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        float s = 0;
        for (int k = 0; k < 4; ++k) s += (i / 8 + k + 1) * (i % 4 + k + 1);
        return std::abs(host[i] - s / 8) < 0.04f;
    });

    CUDA_CHECK(cudaFree(device));
}
