/* demo-meta
{
  "id": "sm80.ptx.matrix.mma_sync_f16",
  "title": "mma.sync f16 accumulator",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "mma.sync.f16"
  ],
  "variants": [
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16"
  ],
  "knowledge_points": [
    "Each lane contributes packed FP16 input fragments; all 128 output elements equal 16*1*2+1."
  ],
  "prerequisites": [
    "sm80.ptx.matrix.ldmatrix",
    "sm80.cuda.numeric.half_conversion"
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

#define HMMA16816(RD0, RD1, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1) \
    asm volatile(                                                   \
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "        \
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};"                 \
        : "=r"(RD0), "=r"(RD1)                                      \
        : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), "r"(RB0), "r"(RB1), "r"(RC0), "r"(RC1))

__global__ void mma_sync_f16_kernel(int* out) {
    unsigned a = 0x3c003c00u, b = 0x40004000u, c = 0x3c003c00u;
    // 每个 lane 的 FP16 accumulator 和结果分别包含四个 half 元素, 封装在两个寄存器中.
    unsigned d0, d1;
    // 整个 warp 计算 16x8x16 tile 的 D = A * B + C, A 为 row-major, B 为 column-major.
    HMMA16816(d0, d1, a, a, a, a, b, b, c, c);
    out[threadIdx.x] = d0 == 0x50205020u && d1 == 0x50205020u;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    mma_sync_f16_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
