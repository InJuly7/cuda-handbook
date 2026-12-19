/* demo-meta
{
  "id": "sm80.ptx.matrix.mma_sync_f32",
  "title": "mma.sync f32 accumulator",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "mma.sync.f32"
  ],
  "variants": [
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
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
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}


__global__ void demo(int* out) {
    unsigned a = 0x3c003c00u, b = 0x40004000u;
    float d0, d1, d2, d3;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%6,%6,%6,%6};"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) : "r"(a), "r"(b), "f"(1.0f));
    out[threadIdx.x] = d0 == 33 && d1 == 33 && d2 == 33 && d3 == 33;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i) {
        assert(host[i] == 1);
    }
    check(cudaFree(device));
}
