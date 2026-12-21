/* demo-meta
{
  "id": "sm80.ptx.memory.st_shared",
  "title": "Shared store",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "st.shared"
  ],
  "variants": [
    "st.shared.u32"
  ],
  "knowledge_points": [
    "st.shared writes a 32-bit input value to a shared-memory byte address selected by the thread index, then adjacent lanes exchange the stored values and write them to global memory."
  ],
  "prerequisites": [
    "sm80.ptx.memory.ld_shared"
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

// st.shared.u32 [addr], value: 向 shared memory 的字节地址 addr 写入 32 位无符号整数.
// ST_SHARED_U32(addr, value): 第一个参数是目标地址, 第二个参数是待存储的数据.
// 无输出操作数. "r"(addr) 传入 32 位 shared 字节地址 (%0), "r"(value) 传入 32 位整数 (%1).
// "memory" 告知编译器指令会写入内存.
#define ST_SHARED_U32(addr, value) asm volatile("st.shared.u32 [%0], %1;" ::"r"(addr), "r"(value) : "memory")

__global__ void st_shared_kernel(const unsigned* in, unsigned* out) {
    __shared__ unsigned data[32];
    // 每个 lane 从 global memory 中对应的 in 元素读取数据.
    unsigned value = in[threadIdx.x];
    // 每个 lane 写入 data + threadIdx.x, 相对数组起始地址的字节偏移为 threadIdx.x * sizeof(unsigned).
    // 将 generic pointer 转为 shared 地址空间的 32 位字节地址.
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(data + threadIdx.x));
    // lane 0 写入 data[0] = 7, lane 31 写入 data[31] = 38.
    ST_SHARED_U32(address, value);
    // 在读取其他 lane 写入的数据前同步 warp, 保证 shared memory 写入可见.
    __syncwarp();
    // T0 读取 T1 写入的 8, T1 读取 T0 写入的 7, 相邻 lane 成对交换数据后写回 out.
    out[threadIdx.x] = data[threadIdx.x ^ 1];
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

    st_shared_kernel<<<1, 32>>>(device_in, device_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out, device_out, sizeof(out), cudaMemcpyDeviceToHost));
    verify::generated(out, [&](int i) { return in[i ^ 1]; });

    CUDA_CHECK(cudaFree(device_in));
    CUDA_CHECK(cudaFree(device_out));
}
