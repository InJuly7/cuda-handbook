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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void mma_block_scaled_kernel(int* out) {
    unsigned a = 0x22222222u, b = 0x22222222u, s = 0x38383838u;
    unsigned short id = 0;
    float c = 0, d0, d1, d2, d3;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%6,%6,%6,%6},"
        " {%7}, {%8,%8}, {%7}, {%8,%8};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a), "r"(b), "f"(c), "r"(s), "h"(id));
    out[threadIdx.x] = d0 == 64 && d1 == 64 && d2 == 64 && d3 == 64;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    mma_block_scaled_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    check(cudaFree(device));
}
