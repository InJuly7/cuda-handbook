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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define LDMATRIX_X1_T(R, addr) asm volatile("ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(R) : "r"(addr) : "memory")
#define LDMATRIX_X2_T(R0, R1, addr) \
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0,%1}, [%2];" : "=r"(R0), "=r"(R1) : "r"(addr) : "memory")
#define LDMATRIX_X4_T(R0, R1, R2, R3, addr)                                            \
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];" \
                 : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3)                              \
                 : "r"(addr)                                                           \
                 : "memory")

__device__ unsigned packed(int matrix, int row, int col) { return unsigned(matrix * 1000 + row * 16 + col); }
__global__ void ldmatrix_trans_kernel(unsigned* out) {
    __shared__ __align__(16) unsigned short tile[4][8][8];
    unsigned lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) tile[i / 64][(i / 8) % 8][i % 8] = packed(i / 64, (i / 8) % 8, i % 8);
    __syncwarp();
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(&tile[lane / 8][lane % 8][0]));
    unsigned a, b, c, d;
    // .trans 修饰符使加载的 fragment 按转置布局解释.
    LDMATRIX_X1_T(a, address);
    out[lane] = a;
    LDMATRIX_X2_T(a, b, address);
    out[32 + lane] = a;
    out[64 + lane] = b;
    LDMATRIX_X4_T(a, b, c, d, address);
    out[96 + lane] = a;
    out[128 + lane] = b;
    out[160 + lane] = c;
    out[192 + lane] = d;
}
int main() {
    unsigned* d = nullptr;
    unsigned result[7][32]{};
    CUDA_CHECK(cudaMalloc(&d, sizeof(result)));
    ldmatrix_trans_kernel<<<1, 32>>>(d);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, d, sizeof(result), cudaMemcpyDeviceToHost));
    int matrices[] = {0, 0, 1, 0, 1, 2, 3};
    verify::check_indices(7, 32, [&](int reg, int lane) {
        int group = lane / 4, pair = (lane % 4) * 2;
        unsigned low = matrices[reg] * 1000 + pair * 16 + group;
        unsigned high = matrices[reg] * 1000 + (pair + 1) * 16 + group;
        return result[reg][lane] == (low | (high << 16));
    });
    CUDA_CHECK(cudaFree(d));
}
