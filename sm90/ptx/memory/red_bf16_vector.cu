/* demo-meta
{
  "id": "sm90.ptx.memory.red_bf16_vector",
  "title": "Vector BF16x2 reduction store",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "red.global.add.noftz.v4.bf16x2"
  ],
  "variants": [],
  "knowledge_points": [
    "A single no-return vector atomic adds eight BF16 values; two lanes contribute without lost updates."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add",
    "sm80.cuda.numeric.bfloat162_conversion"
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

// red.global.add.noftz.v4.bf16x2 [addr],{a,b,c,d}: 原子归约 4 个 packed BF16x2 (共 8 个 BF16 元素).
// 双半字分别做加法, .noftz 保留 subnormal; 各元素具有独立的原子性, 地址须 16 字节对齐.
// "l" 为 64 位 global 地址, 四个 "r" 为 32 位 packed 数据, red 丢弃旧值.
#define RED_BF16X2_V4(addr, a, b, c, d) \
    asm volatile("red.global.add.noftz.v4.bf16x2 [%0],{%1,%2,%3,%4};" ::"l"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory")
__global__ void red_bf16_vector_kernel(unsigned* out) {
    int lane = threadIdx.x;
    unsigned* packed = reinterpret_cast<unsigned*>(out);
    if (lane < 4) packed[lane] = 0;
    __syncwarp();
    if (lane < 2) {
        unsigned v = lane == 0 ? 0x3f803f80u : 0x40004000u;
        // T0 对全部 8 个元素加 1, T1 对全部 8 个元素加 2, BF16 的 3.0 编码为 0x4040.
        RED_BF16X2_V4(packed, v, v, v, v);
    }
    __syncwarp();
}
int main() {
    unsigned host[4]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    red_bf16_vector_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0x40404040u);

    CUDA_CHECK(cudaFree(device));
}
