/* demo-meta
{
  "id": "sm80.ptx.memory.red_release_counter",
  "title": "Release reduction counter",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "red.release.global.gpu.add.u32"
  ],
  "variants": [],
  "knowledge_points": [
    "A release atomic reduction increments a counter without returning the previous value."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add"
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

// red.release.global.gpu.add.u32 [addr],value: 原子读取 *addr, 加 value 并写回 32 位无符号结果.
// red 与 atom.add 的区别是指令没有用于返回旧值的目的寄存器, 只更新内存.
// .global 指 global memory, .gpu 指同一 GPU 的线程作用域, .release 可通过该原子操作发布此前的内存写入.
// 配对的 acquire 观察到发布值后, 能读取已发布的数据; 本例只验证原子计数, 未使用消费者读取其他数据.
// %0=addr ("l", 64 位地址), %1=value ("r", 32 位加数), memory clobber 约束编译器内存重排.
#define RED_RELEASE(addr, value) asm volatile("red.release.global.gpu.add.u32 [%0],%1;" ::"l"(addr), "r"(value) : "memory")
__global__ void red_release_counter_kernel(int* out) {
    // 32 个 lane 都给同一个 out[0] 加 1, 原子更新确保每次增量都会计入最终结果.
    // 一种更新顺序: 0 -> 1 -> 2 -> ... -> 32, host 在 cudaDeviceSynchronize 后验证计数为 32.
    RED_RELEASE(out, 1);
    __syncwarp();
}
int main() {
    int host[1]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    red_release_counter_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 32);

    CUDA_CHECK(cudaFree(device));
}
