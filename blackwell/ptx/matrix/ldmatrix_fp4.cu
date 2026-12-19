/* demo-meta
{
  "id": "blackwell.ptx.matrix.ldmatrix_fp4",
  "title": "Sub-byte ldmatrix",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_120a",
  "learned": false,
  "primitives": [
    "ldmatrix.b4x16_p64"
  ],
  "variants": [
    "ldmatrix.sync.aligned.m8n16.x1.shared.b8x16.b4x16_p64"
  ],
  "knowledge_points": [
    "Load eight rows of sixteen packed four-bit elements with 64 bits of padding per row; unpack each element into a byte."
  ],
  "prerequisites": [
    "sm80.ptx.matrix.ldmatrix",
    "blackwell.ptx.numeric.cvt_fp4"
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
__global__ void ldmatrix_fp4_kernel(unsigned* out) {
    __shared__ __align__(16) unsigned char rows[8][16];
    for (int i = threadIdx.x; i < 128; i += 32) {
        int col = i % 16;
        rows[i / 16][col] = col < 8 ? 0x22 : 0xff;
    }
    __syncwarp();
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(rows[threadIdx.x % 8]));
    unsigned result;
    asm volatile("ldmatrix.sync.aligned.m8n16.x1.shared.b8x16.b4x16_p64 {%0}, [%1];" : "=r"(result) : "r"(addr) : "memory");
    out[threadIdx.x] = result;
}
int main() {
    unsigned *device = nullptr, host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    ldmatrix_fp4_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_of(host, [&](auto x) { return (x & 0x0f0f0f0fu) == 0x02020202u; });
    check(cudaFree(device));
}
