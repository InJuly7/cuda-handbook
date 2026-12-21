/* demo-meta
{
  "id": "sm80.ptx.memory.ld_shared",
  "title": "Shared load",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "ld.shared"
  ],
  "variants": [
    "ld.shared.u32"
  ],
  "knowledge_points": [
    "ld.shared reads a 32-bit value from a shared-memory byte address, with each lane loading its staged input element and writing it to the corresponding output index."
  ],
  "prerequisites": [
    "sm80.cuda.memory.cvta_generic_to_shared",
    "sm80.cuda.synchronization.syncwarp"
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

// ld.shared.u32 dst, [addr]: 从 shared memory 的字节地址 addr 读取 32 位无符号整数.
// LD_SHARED_U32(value, addr): value 接收结果, addr 指向 shared memory 中的元素.
// "=r"(value): 32 位只写输出寄存器, 对应 %0.
// "r"(addr): 32 位输入 shared 字节地址, 对应 %1.
// "memory" 告知编译器指令会访问内存.
#define LD_SHARED_U32(value, addr) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(value) : "r"(addr) : "memory")

__global__ void ld_shared_kernel(const unsigned* in, unsigned* out) {
    __shared__ unsigned data[32];
    // 每个 lane 将 global memory 中对应的输入元素搬运到 shared memory.
    data[threadIdx.x] = in[threadIdx.x];
    __syncwarp();
    // 每个 lane 读取 data + threadIdx.x, 相对数组起始地址的字节偏移为 threadIdx.x * sizeof(unsigned).
    // 将 generic pointer 转为 shared 地址空间的字节地址, 再转换为 PTX 使用的 32 位地址.
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(data + threadIdx.x));
    unsigned value;
    // lane 0 读取 data[0] = 7, lane 31 读取 data[31] = 38.
    LD_SHARED_U32(value, address);
    // 将各自加载的值写回 global memory 中的 out 元素.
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

    ld_shared_kernel<<<1, 32>>>(device_in, device_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out, device_out, sizeof(out), cudaMemcpyDeviceToHost));
    verify::equal(out, in);

    CUDA_CHECK(cudaFree(device_in));
    CUDA_CHECK(cudaFree(device_out));
}
