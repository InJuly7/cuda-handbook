/* demo-meta
{
  "id": "sm80.cuda.numeric.umulhi",
  "title": "__umulhi",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__umulhi"
  ],
  "variants": [],
  "knowledge_points": [
    "Unsigned multiply-high returns the upper 32 bits of the full product."
  ],
  "prerequisites": [],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// __umulhi 返回两个无符号整数完整 64 位乘积的高 32 位.
__global__ void umulhi_kernel(unsigned* out) { out[threadIdx.x] = __umulhi(0xffffffffu, threadIdx.x + 1); }
int main() {
    unsigned host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    umulhi_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return static_cast<unsigned>((0xffffffffull * (i + 1)) >> 32); });

    CUDA_CHECK(cudaFree(device));
}
