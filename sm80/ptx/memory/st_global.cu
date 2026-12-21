/* demo-meta
{
  "id": "sm80.ptx.memory.st_global",
  "title": "Global store",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "st.global"
  ],
  "variants": [
    "st.global.u32"
  ],
  "knowledge_points": [
    "st.global writes a 32-bit value to an aligned global-memory address, with each lane storing its input value at the corresponding output index."
  ],
  "prerequisites": [
    "sm80.ptx.memory.ld_global"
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

// st.global.u32 [addr], value: 将 32 位无符号整数 value 写入 global memory 的字节地址 addr.
// ST_GLOBAL_U32(addr, value): 第一个参数是目标地址, 第二个参数是待存储的数据.
// 无输出操作数. "l"(addr) 传入 64 位地址 (%0), "r"(value) 传入 32 位整数 (%1).
// "memory" 告知编译器指令会写入内存.
#define ST_GLOBAL_U32(addr, value) asm volatile("st.global.u32 [%0], %1;" ::"l"(addr), "r"(value) : "memory")

__global__ void st_global_kernel(const unsigned* in, unsigned* out) {
    // 每个 lane 从对应的 in 元素读取数据.
    unsigned value = in[threadIdx.x];
    // 每个 lane 的写入地址为 out + threadIdx.x, 相对起始地址的字节偏移为 threadIdx.x * sizeof(unsigned).
    // lane 0 写入 out[0] = 7, lane 31 写入 out[31] = 38.
    ST_GLOBAL_U32(out + threadIdx.x, value);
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

    st_global_kernel<<<1, 32>>>(device_in, device_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out, device_out, sizeof(out), cudaMemcpyDeviceToHost));
    verify::equal(out, in);

    CUDA_CHECK(cudaFree(device_in));
    CUDA_CHECK(cudaFree(device_out));
}
