/* demo-meta
{
  "id": "sm80.ptx.matrix.ldmatrix_trans",
  "title": "ldmatrix transpose",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "ldmatrix.trans"
  ],
  "variants": [
    "ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16",
    "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16",
    "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16"
  ],
  "knowledge_points": [
    "Warp collectively loads 8x8 b16 matrices into packed registers; x1, x2 and x4 select matrix count. Transpose exchanges row and column."
  ],
  "prerequisites": [
    "sm80.ptx.matrix.ldmatrix"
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

__device__ unsigned packed(int matrix, int row, int col) { return unsigned(matrix * 1000 + row * 16 + col); }
__global__ void ldmatrix_trans_kernel(unsigned* out) {
    __shared__ __align__(16) unsigned short tile[4][8][8];
    unsigned lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) tile[i / 64][(i / 8) % 8][i % 8] = packed(i / 64, (i / 8) % 8, i % 8);
    __syncwarp();
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(&tile[lane / 8][lane % 8][0]));
    unsigned a, b, c, d;
    asm volatile("ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(a) : "r"(address) : "memory");
    out[lane] = a;
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0,%1}, [%2];" : "=r"(a), "=r"(b) : "r"(address) : "memory");
    out[32 + lane] = a;
    out[64 + lane] = b;
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "r"(address)
                 : "memory");
    out[96 + lane] = a;
    out[128 + lane] = b;
    out[160 + lane] = c;
    out[192 + lane] = d;
}
int main() {
    unsigned* d = nullptr;
    unsigned result[7][32]{};
    check(cudaMalloc(&d, sizeof(result)));
    ldmatrix_trans_kernel<<<1, 32>>>(d);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, d, sizeof(result), cudaMemcpyDeviceToHost));
    int matrices[] = {0, 0, 1, 0, 1, 2, 3};
    verify::check_indices(7, 32, [&](int reg, int lane) {
        int group = lane / 4, pair = (lane % 4) * 2;
        unsigned low = matrices[reg] * 1000 + pair * 16 + group;
        unsigned high = matrices[reg] * 1000 + (pair + 1) * 16 + group;
        return result[reg][lane] == (low | (high << 16));
    });
    check(cudaFree(d));
}
