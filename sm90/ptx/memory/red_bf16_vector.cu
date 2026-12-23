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

// red.global.add.noftz.v4.bf16x2 [addr],{a,b,c,d}: 向 global memory 的 4 个 BF16x2 word 执行逐元素原子加.
// .v4 指 4 个向量分量, .bf16x2 指每个 32 bit 分量打包两个 16 bit BF16, 共 8 个元素 (16 B).
// 每个 word 的低/高半字各自加法, 各 BF16 具有独立原子性, 整个 16 B 向量并非一个整体原子事务.
// .noftz 保留 BF16 非规格化数, 地址要求 16 字节对齐; red 仅更新内存, 无返回旧值的寄存器.
// %0=addr ("l",64 位 global 地址), %1..%4=四个 packed 32 位加数 ("r").
#define RED_BF16X2_V4(addr, a, b, c, d) \
    asm volatile("red.global.add.noftz.v4.bf16x2 [%0],{%1,%2,%3,%4};" ::"l"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory")
__global__ void red_bf16_vector_kernel(const unsigned* in, unsigned* out) {
    int lane = threadIdx.x;
    unsigned* packed = reinterpret_cast<unsigned*>(out);
    if (lane < 2) {
        unsigned v = in[lane];
        // word 中每个 BF16 半字的原始编码: 1.0=0x3F80, 2.0=0x4000, 3.0=0x4040.
        //        word0         word1         word2         word3
        // 初值   0x00000000    0x00000000    0x00000000    0x00000000
        // T0加   0x3F803F80    0x3F803F80    0x3F803F80    0x3F803F80 (8 个 1.0)
        // T1加   0x40004000    0x40004000    0x40004000    0x40004000 (8 个 2.0)
        // 结果   0x40404040    0x40404040    0x40404040    0x40404040 (8 个 3.0)
        RED_BF16X2_V4(packed, v, v, v, v);
    }
    __syncwarp();
}
int main() {
    unsigned host[4]{}, *device = nullptr;
    unsigned host_in[2] = {0x3f803f80u, 0x40004000u};
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    red_bf16_vector_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0x40404040u);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
