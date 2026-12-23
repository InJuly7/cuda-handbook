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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define LDMATRIX_X1_FP4(R, addr) asm volatile("ldmatrix.sync.aligned.m8n16.x1.shared.b8x16.b4x16_p64 {%0}, [%1];" : "=r"(R) : "r"(addr) : "memory")

__global__ void ldmatrix_fp4_kernel(const unsigned char* in, unsigned* out) {
    __shared__ __align__(16) unsigned char rows[8][16];
    for (int i = threadIdx.x; i < 128; i += 32) {
        int col = i % 16;
        rows[i / 16][col] = in[i];
    }
    __syncwarp();
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(rows[threadIdx.x % 8]));
    unsigned result;
    LDMATRIX_X1_FP4(result, addr);
    out[threadIdx.x] = result;
}
int main() {
    unsigned *device = nullptr, host[32]{};
    unsigned char host_in[128];
    for (int i = 0; i < 128; ++i) host_in[i] = i % 16 < 8 ? 0x22 : 0xff;
    unsigned char* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    ldmatrix_fp4_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_of(host, [&](auto x) { return (x & 0x0f0f0f0fu) == 0x02020202u; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
