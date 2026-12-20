/* demo-meta
{
  "id": "sm80.cuda.numeric.byte_perm",
  "title": "__byte_perm",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__byte_perm"
  ],
  "variants": [],
  "knowledge_points": [
    "Selector nibbles select bytes from two 32-bit input words."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.bitcast"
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// 选择器 0x6420 从低字节到高字节依次选取输入的字节 0, 2, 4, 6.
__global__ void byte_perm_kernel(unsigned* out) { out[threadIdx.x] = __byte_perm(0x03020100u, 0x07060504u, 0x6420); }
int main() {
    unsigned host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    byte_perm_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0x06040200u);

    CUDA_CHECK(cudaFree(device));
}
