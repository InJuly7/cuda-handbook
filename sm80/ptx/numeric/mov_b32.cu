/* demo-meta
{
  "id": "sm80.ptx.numeric.mov_b32",
  "title": "Bitwise register move",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "mov.b32"
  ],
  "variants": [],
  "knowledge_points": [
    "mov.b32 preserves an exact bit pattern."
  ],
  "prerequisites": [
    "sm80.ptx.execution.laneid"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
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

// 直接复制 32 位 bit pattern, 不按浮点或整数数值转换.
#define MOV_B32(dst, src) asm volatile("mov.b32 %0, %1;" : "=r"(dst) : "r"(src))

__global__ void mov_b32_kernel(unsigned input, unsigned* out) {
    unsigned value;
    MOV_B32(value, input);
    out[threadIdx.x] = value;
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    mov_b32_kernel<<<1, 32>>>(0x3f800000u, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0x3f800000u);
    CUDA_CHECK(cudaFree(device));
}
