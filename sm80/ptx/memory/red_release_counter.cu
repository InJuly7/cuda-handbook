/* demo-meta
{
  "id": "sm80.ptx.memory.red_release_counter",
  "title": "Release reduction counter",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "red.release.global.gpu.add.u32",
    "ld.acquire.gpu.global.u32"
  ],
  "variants": [],
  "knowledge_points": [
    "A release atomic reduction increments a counter without returning the previous value.",
    "An acquire load observing the final counter value synchronizes with all producer release increments before reading their payloads."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
  ],
  "warp_reason": "A producer warp publishes 32 payloads and a consumer warp waits for them with acquire loads."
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
// .global 指 global memory,
// .gpu 指同一 GPU 的线程作用域,
// .release 可通过该原子操作发布此前的内存写入.
// 配对的 acquire 观察到发布值后, 能读取已发布的数据.
// %0=addr ("l", 64 位地址), %1=value ("r", 32 位加数), memory clobber 约束编译器内存重排.
#define RED_RELEASE(addr, value) asm volatile("red.release.global.gpu.add.u32 [%0],%1;" ::"l"(addr), "r"(value) : "memory")
// ld.acquire.gpu.global.u32 value,[addr]: 从 global memory 读取 32 位无符号值.
// .acquire 与同一地址上的 release 配对, .gpu 覆盖同一 GPU 内的线程.
// %0=value ("=r", 32 位输出寄存器), %1=addr ("l", 64 位地址), memory clobber 约束编译器内存重排.
#define LD_ACQUIRE(value, addr) asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(value) : "l"(addr) : "memory")
__global__ void red_release_counter_kernel(unsigned int* counter, int* payload, int* out) {
    int i = threadIdx.x;
    if (i < 32) {
        // Warp 0 (T0..T31): 每个 lane 先写入自己的数据, 再对同一个 counter 原子加 1, 发布此前写入.
        payload[i] = i + 1;
        RED_RELEASE(counter, 1u);
    } else {
        // Warp 1 (T32..T63): 用 acquire 反复读取 counter, 等待 32 次 release 原子加法全部完成.
        unsigned int count;
        do {
            LD_ACQUIRE(count, counter);
        } while (count < 32);
        // counter 的 Read-Modify-Write (原子读-改-写) 操作形成连续的原子更新链.
        // acquire 读到 32 后可观察全部生产者发布的数据.
        // 此时 T32 读取 payload[0]=1, T63 读取 payload[31]=32, 无需额外的 block barrier.
        out[i - 32] = payload[i - 32];
    }
}
int main() {
    unsigned int host_counter[1]{}, *device_counter = nullptr;
    int host[32]{}, *device_payload = nullptr, *device_out = nullptr;
    CUDA_CHECK(cudaMalloc(&device_counter, sizeof(host_counter)));
    CUDA_CHECK(cudaMalloc(&device_payload, sizeof(host)));
    CUDA_CHECK(cudaMalloc(&device_out, sizeof(host)));
    CUDA_CHECK(cudaMemset(device_counter, 0, sizeof(host_counter)));
    CUDA_CHECK(cudaMemset(device_payload, 0, sizeof(host)));
    CUDA_CHECK(cudaMemset(device_out, 0, sizeof(host)));

    red_release_counter_kernel<<<1, 64>>>(device_counter, device_payload, device_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host_counter, device_counter, sizeof(host_counter), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host, device_out, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host_counter, 32u);
    verify::generated(host, [](int i) { return i + 1; });

    CUDA_CHECK(cudaFree(device_counter));
    CUDA_CHECK(cudaFree(device_payload));
    CUDA_CHECK(cudaFree(device_out));
}
