/* demo-meta
{
  "id": "sm80.combination.memory.fp8_v_transpose_pack",
  "title": "Pack-transpose FP8 V registers",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Two four-byte registers are interleaved into even and odd rows for the next matrix operand layout."
  ],
  "prerequisites": [
    "sm80.combination.memory.byte_interleave_0189"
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

__global__ void fp8_v_transpose_pack_kernel(unsigned a, unsigned b, unsigned* out) {
    // 第一个寄存器收集两个源 word 的偶数索引字节, 第二个收集奇数索引字节.
    out[2 * threadIdx.x] = __byte_perm(a, b, 0x6240);
    out[2 * threadIdx.x + 1] = __byte_perm(a, b, 0x7351);
}
int main() {
    unsigned host[64]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fp8_v_transpose_pack_kernel<<<1, 32>>>(0x03020100u, 0x0b0a0908u, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i % 2 ? 0x0b030901u : 0x0a020800u; });

    CUDA_CHECK(cudaFree(device));
}
