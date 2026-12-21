/* demo-meta
{
  "id": "sm80.ptx.memory.ld_global",
  "title": "Global load",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "ld.global"
  ],
  "variants": [
    "ld.global.u32"
  ],
  "knowledge_points": [
    "ld.global reads aligned global memory by its 64-bit address, with each lane loading a distinct input element using its thread index."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memcpy"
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

// ld.global.u32 dst, [addr]: 从 global memory 的字节地址 addr 加载一个 32 位无符号整数到 dst.
// LD_GLOBAL_U32(value, addr): value 为接收结果的变量, addr 为待读取数据的地址.
// "=r"(value): 32 位只写输出寄存器, 对应 %0.
// "l"(addr): 64 位输入地址, 对应 %1.
// "memory" 表示 asm 会访问内存, 约束编译器对其前后的访存优化.
#define LD_GLOBAL_U32(value, addr) asm volatile("ld.global.u32 %0, [%1];" : "=r"(value) : "l"(addr) : "memory")

__global__ void ld_global_kernel(const unsigned* in, unsigned* out) {
    unsigned value;
    // 每个 lane 的读取地址为 in + threadIdx.x, 相对起始地址的字节偏移为 threadIdx.x * sizeof(unsigned).
    // lane 0 读取 in[0] = 7, lane 31 读取 in[31] = 38.
    LD_GLOBAL_U32(value, in + threadIdx.x);
    // 将各自加载的值写入对应的 out 元素.
    out[threadIdx.x] = value;
}

int main() {
    unsigned in[32]{}, out[32]{};
    unsigned *device_in = nullptr, *device_out = nullptr;
    for (unsigned i = 0; i < 32; ++i) {
        in[i] = i + 7;
    }
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(in)));
    CUDA_CHECK(cudaMalloc(&device_out, sizeof(out)));
    CUDA_CHECK(cudaMemcpy(device_in, in, sizeof(in), cudaMemcpyHostToDevice));

    ld_global_kernel<<<1, 32>>>(device_in, device_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out, device_out, sizeof(out), cudaMemcpyDeviceToHost));
    verify::equal(out, in);

    CUDA_CHECK(cudaFree(device_in));
    CUDA_CHECK(cudaFree(device_out));
}
