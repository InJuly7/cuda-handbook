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

// red.release.global.gpu.add.u32 [addr],value: 对 global 32 位无符号计数器做原子归约加法.
// .release 提供发布语义, .gpu 作用域覆盖同一 GPU 的线程; red 无返回寄存器.
// "l"/"r" 对应 64 位地址/32 位 value, memory clobber 约束编译器重排.
#define RED_RELEASE(addr, value) asm volatile("red.release.global.gpu.add.u32 [%0],%1;" ::"l"(addr), "r"(value) : "memory")
__global__ void red_release_counter_kernel(int* out) {
    int i = threadIdx.x;
    if (i == 0) out[0] = 0;
    __syncwarp();
    // 执行 GPU scope 的 release 原子加法, 不使用返回旧值的目标寄存器.
    RED_RELEASE(out, 1);
    __syncwarp();
}
int main() {
    int host[1]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    red_release_counter_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 32);

    CUDA_CHECK(cudaFree(device));
}
