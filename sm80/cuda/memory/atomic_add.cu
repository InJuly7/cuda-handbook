/* demo-meta
{
  "id": "sm80.cuda.memory.atomic_add",
  "title": "atomicAdd",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "atomicAdd"
  ],
  "variants": [],
  "knowledge_points": [
    "Atomic addition serializes updates to a single address."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memset",
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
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

__global__ void atomic_add_kernel(int* out) {
    // atomicAdd(address, val) 原子地执行读-改-写操作, 等价于一次不可分割的 *address += val.
    // address: 要修改的设备内存地址. 32 个线程均传入同一个 out.
    // val: 要累加的增量 (1).
    // 返回值为本次原子操作前的旧值.
    // 同一地址初值为 0, 32 次累加完成后得到 32, 不会丢失增量.
    // 常用于计数器, 直方图或多个线程对同一位置的累加.
    atomicAdd(out, 1);
}

int main() {
    int* device = nullptr;
    int host[1]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    atomic_add_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 32);
    CUDA_CHECK(cudaFree(device));
}
