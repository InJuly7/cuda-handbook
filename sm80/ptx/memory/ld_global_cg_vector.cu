/* demo-meta
{
  "id": "sm80.ptx.memory.ld_global_cg_vector",
  "title": "Cache-global vector load",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "ld.global.cg.v4"
  ],
  "variants": [],
  "knowledge_points": [
    "A 16-byte vector loaded with .cg returns four independent aligned words."
  ],
  "prerequisites": [
    "sm80.ptx.memory.ld_global",
    "sm80.cuda.memory.vector_load"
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

// 功能: 每个 lane 用一条向量 load 指令, 从 global memory 连续读取 16 字节的数据, 分别存入 4 个寄存器.
// 读取结果等价于 4 次标量 load, 可减少访存指令数量. .cg 以 L2 为缓存目标, 绕过 L1.
// ld.global.cg.v4.s32 {d0,d1,d2,d3}, [addr]: .v4.s32 表示 4 个有符号 32 位整数, 地址需 16 字节对齐.
// "=r" 为四个 32 位输出, "l" 为 64 位 global 地址, memory clobber 约束编译器重排.
#define LD_CG_V4(a, b, c, d, addr) \
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(addr) : "memory")
__global__ void ld_global_cg_vector_kernel(const int* in, int* out) {
    int i = threadIdx.x;
    // T0 读取 in[0..3], T1 读取 in[4..7], ..., T31 读取 in[124..127].
    // cudaMalloc 返回的基址满足对齐要求, 每个 lane 的地址偏移 i*16 字节, 也满足 16 字节对齐.
    int offset = 4 * i;
    int a, b, c, d;
    LD_CG_V4(a, b, c, d, in + offset);
    // 每个 lane 将自己的 4 个寄存器写回独立的输出区间, 线程间无需同步.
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

    ld_global_cg_vector_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, source);

    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
