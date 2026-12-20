/* demo-meta
{
  "id": "sm80.cuda.numeric.fmaf_rn",
  "title": "fmaf rn",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__fmaf_rn"
  ],
  "variants": [],
  "knowledge_points": [
    "Explicit round-to-nearest float FMA."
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// __fmaf_rn 计算 a * b + c, 只在最后执行一次 nearest-even 舍入.
__global__ void fmaf_rn_kernel(float* out) { out[threadIdx.x] = __fmaf_rn(1.5f, 2.0f, 1.0f); }

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    fmaf_rn_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 4.0f);
    CUDA_CHECK(cudaFree(device));
}
