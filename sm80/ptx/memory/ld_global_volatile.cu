/* demo-meta
{
  "id": "sm80.ptx.memory.ld_global_volatile",
  "title": "Volatile vector global load",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "ld.volatile.global"
  ],
  "variants": [],
  "knowledge_points": [
    "An aligned vector volatile load preserves four input words in order."
  ],
  "prerequisites": [
    "sm80.ptx.memory.ld_global"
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

// ld.volatile.global.v4.s32 {d0,d1,d2,d3}, [addr]: 从 global 读取连续 4 个 signed 32 位 word.
// .v4 要求地址自然对齐到 16 字节, .volatile 具有 relaxed system-scope 语义并约束访问优化.
// "=r" 为 32 位输出寄存器, "l" 为 64 位地址, memory clobber 约束编译器的内存重排.
#define LD_GLOBAL_V4(a, b, c, d, addr) \
    asm volatile("ld.global.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(addr) : "memory")
#define LD_VOLATILE_V4(a, b, c, d, addr) \
    asm volatile("ld.volatile.global.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(addr) : "memory")
// 两个宏都使用 asm volatile, 因此 NVCC 保留内联汇编; PTX 的 .volatile 进一步约束 ptxas 的访存优化.
// CUDA 13.0.88, sm_80, -O2 实测 SASS: 普通版本只有 1 条 LDG.E.128,
// .volatile 版本仍有 2 条 LDG.E.128.STRONG.SYS. 两个 kernel 的数据结果相同.
__global__ void ld_global_repeat_kernel(const int* in, int* out) {
    int offset = 4 * threadIdx.x;
    int a, b, c, d;
    // 第一次普通 load 的结果被第二次覆盖, ptxas 可以删除这次无用读取.
    LD_GLOBAL_V4(a, b, c, d, in + offset);
    LD_GLOBAL_V4(a, b, c, d, in + offset);
    out[offset] = a;
    out[offset + 1] = b;
    out[offset + 2] = c;
    out[offset + 3] = d;
}

__global__ void ld_global_volatile_kernel(const int* in, int* out) {
    int offset = 4 * threadIdx.x;
    int a, b, c, d;
    // 即使第一次 load 的结果被覆盖, .volatile 也要求保留该次读取.
    LD_VOLATILE_V4(a, b, c, d, in + offset);
    LD_VOLATILE_V4(a, b, c, d, in + offset);
    out[offset] = a;
    out[offset + 1] = b;
    out[offset + 2] = c;
    out[offset + 3] = d;
}

int main() {
    int source[128], result[128]{}, *input = nullptr, *output = nullptr;
    for (int i = 0; i < 128; ++i) source[i] = i + 1;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    ld_global_repeat_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, source);

    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    ld_global_volatile_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, source);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
