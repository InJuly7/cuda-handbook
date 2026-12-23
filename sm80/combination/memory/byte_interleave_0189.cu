/* demo-meta
{
  "id": "sm80.combination.memory.byte_interleave_0189",
  "title": "Byte interleave using permutation",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Two source words are permuted into alternating low/high halves, the basic register operation for FP8 V transposes."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.byte_perm"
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

__global__ void byte_interleave_0189_kernel(unsigned x, unsigned y, unsigned* out) {
    // 选择器 0x5410 和 0x7632 分别合并两个源寄存器的低, 高两个字节.
    out[2 * threadIdx.x] = __byte_perm(x, y, 0x5410);
    out[2 * threadIdx.x + 1] = __byte_perm(x, y, 0x7632);
}
int main() {
    unsigned host[64]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    byte_interleave_0189_kernel<<<1, 32>>>(0x03020100u, 0x0b0a0908u, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i % 2 ? 0x0b0a0302u : 0x09080100u; });

    CUDA_CHECK(cudaFree(device));
}
