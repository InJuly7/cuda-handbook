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

// cvt.u64.u32 dst,src: 将 src 从无符号 32 位整数 (.u32) 转换为无符号 64 位整数 (.u64).
// 无符号整数转换到更宽的类型时进行零扩展: dst[63:32] 全为 0, dst[31:0] 等于 src 的 32 bit 原编码.
// %0=dst ("=l", 64 位输出寄存器), %1=src ("r", 32 位输入寄存器).
#define CVT_U64_U32(dst, src) asm volatile("cvt.u64.u32 %0,%1;" : "=l"(dst) : "r"(src))
__global__ void cvt_u64_u32_kernel(const unsigned* in, unsigned long long* out) {
    unsigned v = in[threadIdx.x];
    unsigned long long z;
    // 输入 v 从 0xFFFFFFF0 到 0xFFFFFFFF, 最高 bit 均为 1, 作为 unsigned 仍表示正整数.
    // T0: 0xFFFFFFF0 -> 0x00000000FFFFFFF0 (4294967280)
    // T15:0xFFFFFFFF -> 0x00000000FFFFFFFF (4294967295)
    // 高 32 bit 均为 0, 扩宽前后整数数值完全相同 (T16..T31 重复这一组输入).
    CVT_U64_U32(z, v);
    out[threadIdx.x] = z;
}
int main() {
    unsigned long long host[32]{}, *device = nullptr;
    unsigned host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = 0xfffffff0u + i % 16;
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cvt_u64_u32_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return 0xfffffff0ull + i % 16; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
