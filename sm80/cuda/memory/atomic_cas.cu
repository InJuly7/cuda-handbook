/* demo-meta
{
  "id": "sm80.cuda.memory.atomic_cas",
  "title": "atomicCAS",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "atomicCAS"
  ],
  "variants": [],
  "knowledge_points": [
    "Atomic compare-and-swap changes the value only if it equals the expected value."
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

__global__ void atomic_cas_kernel(int* out) {
    // CAS = Compare And Swap (比较并交换).
    // atomicCAS(address, compare, val) 原子地比较旧值并按条件写入新值.
    // address: 目标设备内存地址, compare: 期望的旧值, val: 要写入的新值.
    // 若 *address == compare, 写入 val. 无论是否写入, 都返回本次操作前的旧值 *out.
    // 本例初值为 0, 首个成功的线程将 0 改为 7, 后续线程比较失败, 最终值为 7.
    // 常用于无锁状态切换或构造其他原子操作.
    atomicCAS(out, 0, 7);
}

int main() {
    int* device = nullptr;
    int host[1]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    atomic_cas_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 7);
    CUDA_CHECK(cudaFree(device));
}
