/* demo-meta
{
  "id": "sm80.cuda.synchronization.threadfence",
  "title": "Device fence with atomic publication",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__threadfence"
  ],
  "variants": [],
  "knowledge_points": [
    "A release device fence before a relaxed atomic store and an acquire device fence after a relaxed atomic load publish the payload."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add",
    "sm80.cuda.memory.atomic_exch"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "warp_reason": "Separate producer and consumer warps avoid depending on divergent lane forward progress."
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda/atomic>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void threadfence_kernel(int payload, int* data) {
    // data[0] 是 ready 标记, data[1] 是生产者写入的数据, data[2] 是消费者读回的结果.
    // cuda::atomic_ref<int, cuda::thread_scope_device> 对 data[0] 进行 GPU 范围的原子访问.
    // __threadfence() 无参数, 约束调用线程在 device 范围内的内存操作顺序.
    // 它是内存栅栏 (fence), 不会像 __syncthreads() 那样等待其他线程到达.
    // 创建一个绑定到 data[0] 的原子引用 ready
    cuda::atomic_ref<int, cuda::thread_scope_device> ready(data[0]);
    if (threadIdx.x == 0) {
        // T0 是生产者, 先写入数据, 再通过 fence 和原子 store 发布 ready = 1.
        data[1] = payload;
        // 编译器通过指令调度 (Instruction Scheduling) 和指令重排序 (Instruction Reordering) 优化执行效率.
        // fence 对编译器和 GPU 硬件施加内存顺序约束, 禁止破坏该顺序的访存指令重排序.
        // 其他 device 线程不能观察到 ready = 1 的写入早于 data[1] = 42 的写入.
        __threadfence();
        // store(value, order): 写入标记值 1, 内存顺序由前面的 fence 建立.
        ready.store(1, cuda::memory_order_relaxed);
    } else if (threadIdx.x == 32) {
        // T32 是另一个 warp 中的消费者, 通过原子 load 等待 ready 变为 1.
        while (ready.load(cuda::memory_order_relaxed) == 0) {
        }
        // 读取到发布标记后执行 fence, 才读取生产者写入的 data[1].
        // 配对的 fence 和原子 flag 建立发布/获取关系, T32 得到 T0 写入的 42.
        __threadfence();
        data[2] = data[1];
    }
}
int main() {
    int host[3]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    threadfence_kernel<<<1, 64>>>(42, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::require(host[0] == 1 && host[1] == 42 && host[2] == 42);
    CUDA_CHECK(cudaFree(device));
}
