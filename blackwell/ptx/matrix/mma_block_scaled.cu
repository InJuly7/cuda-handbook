/* demo-meta
{
  "id": "blackwell.ptx.matrix.mma_block_scaled",
  "title": "SM120 block-scaled MMA",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_120a",
  "learned": false,
  "primitives": [
    "mma.sync.block_scale"
  ],
  "variants": [
    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"
  ],
  "knowledge_points": [
    "Warp-level FP4 block-scaled MMA takes packed E2M1 fragments and UE4M3 scale factors; all unit inputs should sum to 64."
  ],
  "prerequisites": [
    "blackwell.ptx.numeric.cvt_fp4",
    "sm80.ptx.matrix.mma_sync_f32"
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

#define MMA_M16N8K64_BLOCK_SCALED(RD0, RD1, RD2, RD3, RA, RB, RC, scale, id)                                  \
    asm volatile(                                                                                             \
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 " \
        "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%6,%6,%6,%6},"                                               \
        " {%7}, {%8,%8}, {%7}, {%8,%8};"                                                                      \
        : "=f"(RD0), "=f"(RD1), "=f"(RD2), "=f"(RD3)                                                          \
        : "r"(RA), "r"(RB), "f"(RC), "r"(scale), "h"(id))

__global__ void mma_block_scaled_kernel(unsigned a, unsigned b, unsigned s, float c, int* out) {
    unsigned short id = 0;
    float d0, d1, d2, d3;
    MMA_M16N8K64_BLOCK_SCALED(d0, d1, d2, d3, a, b, c, s, id);
    out[threadIdx.x] = d0 == 64 && d1 == 64 && d2 == 64 && d3 == 64;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    mma_block_scaled_kernel<<<1, 32>>>(0x22222222u, 0x22222222u, 0x38383838u, 0.f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
