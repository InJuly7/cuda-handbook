/* demo-meta
{
  "id": "sm90.ptx.matrix.stmatrix_trans",
  "title": "stmatrix transpose",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "stmatrix.trans"
  ],
  "variants": [
    "stmatrix.sync.aligned.x1.trans.m8n8.shared.b16",
    "stmatrix.sync.aligned.x2.trans.m8n8.shared.b16",
    "stmatrix.sync.aligned.x4.trans.m8n8.shared.b16"
  ],
  "knowledge_points": [
    "Warp stores packed register fragments into one, two, or four shared-memory matrices; every element is checked."
  ],
  "prerequisites": [
    "sm90.ptx.matrix.stmatrix"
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

#define STMATRIX_X1_T(addr, R) asm volatile("stmatrix.sync.aligned.x1.trans.m8n8.shared.b16 [%0], {%1};" ::"r"(addr), "r"(R) : "memory")
#define STMATRIX_X2_T(addr, R0, R1) \
    asm volatile("stmatrix.sync.aligned.x2.trans.m8n8.shared.b16 [%0], {%1,%2};" ::"r"(addr), "r"(R0), "r"(R1) : "memory")
#define STMATRIX_X4_T(addr, R0, R1, R2, R3) \
    asm volatile("stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(R0), "r"(R1), "r"(R2), "r"(R3) : "memory")

__global__ void stmatrix_trans_kernel(unsigned short* out) {
    __shared__ __align__(16) unsigned short s[4][8][8];
    unsigned lane = threadIdx.x;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(&s[lane / 8][lane % 8][0]));
    unsigned v[4];
    for (unsigned i = 0; i < 4; ++i) {
        unsigned low = i * 1000 + lane * 2;
        v[i] = low | ((low + 1) << 16);
    }
    STMATRIX_X1_T(address, v[0]);
    __syncwarp();
    for (int i = lane; i < 64; i += 32) out[i] = s[0][i / 8][i % 8];
    __syncwarp();
    STMATRIX_X2_T(address, v[0], v[1]);
    __syncwarp();
    for (int i = lane; i < 128; i += 32) out[64 + i] = s[i / 64][(i / 8) % 8][i % 8];
    __syncwarp();
    STMATRIX_X4_T(address, v[0], v[1], v[2], v[3]);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) out[192 + i] = s[i / 64][(i / 8) % 8][i % 8];
}
int main() {
    unsigned short host[448]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    stmatrix_trans_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    auto expected = [](int i) {
        int m = i / 64, r = (i / 8) % 8, c = i % 8;
        return m * 1000 + c * 8 + r;
    };
    verify::generated(host, 64, expected);
    verify::generated(host + 64, 128, expected);
    verify::generated(host + 192, 256, expected);
    CUDA_CHECK(cudaFree(device));
}
