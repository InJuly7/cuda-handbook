/* demo-meta
{
  "id": "sm80.cuda.memory.atomic_min",
  "title": "atomicMin",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "atomicMin"
  ],
  "variants": [],
  "knowledge_points": [
    "Atomic minimum retains the smallest submitted operand."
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

__global__ void atomic_min_kernel(const int* in, int* out) {
    // atomicMin(address, val) 原子地将 *address 更新为 min(*address, val).
    // address: 要更新的设备内存地址. 所有线程共享同一个 out.
    // val: 当前线程提交的候选值为 -threadIdx.x (0~-31).
    // 返回值为本次原子操作前的旧值. 初值为 0, 最终 out 为最小值 -31.
    // 可用于多个线程共同更新全局最小值.
    atomicMin(out, in[threadIdx.x]);
}

int main() {
    int* device = nullptr;
    int host[1]{};
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = -i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    atomic_min_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, -31);
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
