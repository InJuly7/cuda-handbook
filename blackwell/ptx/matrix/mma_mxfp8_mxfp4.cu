/* demo-meta
{
  "id": "blackwell.ptx.matrix.mma_mxfp8_mxfp4",
  "title": "MXFP8 x MXFP4 block-scaled MMA",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_120a",
  "learned": false,
  "primitives": [
    "mma.sync.block_scale.e4m3.e2m1"
  ],
  "variants": [],
  "knowledge_points": [
    "E4M3 activations and E2M1 weight operands share the same exponent-only scaling interface."
  ],
  "prerequisites": [
    "blackwell.ptx.matrix.mma_mxfp8",
    "blackwell.ptx.matrix.ldmatrix_fp4"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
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

#define MMA_MIXED(d0, d1, d2, d3, a, b, c, sa, sb, id)                                                        \
    asm volatile(                                                                                             \
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 " \
        "{%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%6,%6,%6,%6},{%7},{%9,%9},{%8},{%9,%9};"                        \
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)                                                              \
        : "r"(a), "r"(b), "f"(c), "r"(sa), "r"(sb), "h"(id))
__global__ void mma_mxfp8_mxfp4_kernel(unsigned a, unsigned b, unsigned sa, unsigned sb, float c, int* out) {
    unsigned short id = 0;
    float d0, d1, d2, d3;
    MMA_MIXED(d0, d1, d2, d3, a, b, c, sa, sb, id);
    out[threadIdx.x] = d0 == 64 && d1 == 64 && d2 == 64 && d3 == 64;
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    mma_mxfp8_mxfp4_kernel<<<1, 32>>>(0x38383838u, 0x02020202u, 128, 127, 0.f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);

    CUDA_CHECK(cudaFree(device));
}
