/* demo-meta
{
  "id": "sm90.ptx.memory.red_bf16_vector",
  "title": "Vector BF16x2 reduction store",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_90",
  "learned": true,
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

// CUDA_CHECK(call): 检查 CUDA Runtime API 的调用结果.
// 执行 call 一次, 若返回值不是 cudaSuccess, 则打印文件名, 行号和错误信息并退出程序.
// call: 返回 cudaError_t 的 CUDA Runtime API 调用表达式.
#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// red.global.add.noftz.v4.bf16x2 [addr], {a, b, c, d}: 逐元素执行 8 次 BF16 原子加.
// 从 addr 起将 a, b, c, d 分别加到连续 4 个字中. 每个 BF16 独立保证原子性, 整个向量不保证同时更新, 指令不返回旧值.
// addr (%0, "l"): 全局内存中 16 字节对齐的 64 位首地址.
// a (%1, "r"):    32 位寄存器, 低半字和高半字分别累加到第 0 和第 1 个 BF16 元素.
// b (%2, "r"):    32 位寄存器, 低半字和高半字分别累加到第 2 和第 3 个 BF16 元素.
// c (%3, "r"):    32 位寄存器, 低半字和高半字分别累加到第 4 和第 5 个 BF16 元素.
// d (%4, "r"):    32 位寄存器, 低半字和高半字分别累加到第 6 和第 7 个 BF16 元素.
#define RED_BF16X2_V4(addr, a, b, c, d) \
    asm volatile("red.global.add.noftz.v4.bf16x2 [%0],{%1,%2,%3,%4};" ::"l"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory")
__global__ void red_bf16_vector_kernel(const unsigned* in, unsigned* out) {
    int lane = threadIdx.x;
    unsigned* packed = reinterpret_cast<unsigned*>(out);
    if (lane < 2) {
        unsigned v = in[lane];
        // .noftz 保留 BF16 非规格化数. T0 和 T1 都向同一地址累加, 谁先执行都得到相同的 8 个结果.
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
