/* demo-meta
{
  "id": "sm80.ptx.numeric.cvt_u64_u32",
  "title": "PTX zero-extension conversion",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cvt.u64.u32"
  ],
  "variants": [],
  "knowledge_points": [
    "cvt.u64.u32 preserves the unsigned low 32 bits and clears the upper bits."
  ],
  "prerequisites": [
    "sm80.ptx.numeric.mov_b32"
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

// cvt.u64.u32 dst,src 指定无符号目的和源类型, 将 32 位源零扩展到 64 位.
// "=l" 对应 64 位输出, "r" 对应 32 位输入; 本例高 32 位为 0, 低 32 位保留原编码.
#define CVT_U64_U32(dst, src) asm volatile("cvt.u64.u32 %0,%1;" : "=l"(dst) : "r"(src))
__global__ void cvt_u64_u32_kernel(unsigned long long* out) {
    unsigned v = 0xfffffff0u + threadIdx.x % 16;
    unsigned long long z;
    // 将无符号 32 位操作数零扩展到 64 位寄存器.
    CVT_U64_U32(z, v);
    out[threadIdx.x] = z;
}
int main() {
    unsigned long long host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cvt_u64_u32_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return 0xfffffff0ull + i % 16; });

    CUDA_CHECK(cudaFree(device));
}
