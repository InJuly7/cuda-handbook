/* demo-meta
{
  "id": "sm80.cuda.memory.shared_memory",
  "title": "Shared memory",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__shared__"
  ],
  "variants": [],
  "knowledge_points": [
    "Each block has its own shared array; each lane reads its initialized element.",
    "All threads in a block can access the same shared memory during the block's lifetime; cross-thread communication requires appropriate synchronization.",
    "On-chip shared memory generally offers lower latency and higher bandwidth than global memory without bank conflicts, enabling data reuse and fewer global memory accesses (conceptual)."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/",
    "https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory"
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

__global__ void shared_memory_kernel(const int* in, int* out) {
    // 每个 block 拥有独立的一份 shared 数组, block 内所有线程均可访问, 生命周期与 block 相同.
    // SMem 位于 SM 片上, 无 bank conflict 时访问延迟通常低于 GMem, 带宽更高.
    // 常用于线程间交换数据以及缓存和复用 GMem 数据, 减少对 GMem 的重复访问.
    // 读取其他线程写入的 shared 数据前, 需要适当的同步, 如 __syncthreads().
    __shared__ int s[32];
    // 本实验验证各线程自身元素的读写结果, SMem 的访存性能仅作为概念学习.
    s[threadIdx.x] = in[blockIdx.x * 32 + threadIdx.x];
    out[blockIdx.x * 32 + threadIdx.x] = s[threadIdx.x];
}

int main() {
    int* device = nullptr;
    int host[64]{};
    int host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i % 32 + 3;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    shared_memory_kernel<<<2, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i % 32 + 3; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
