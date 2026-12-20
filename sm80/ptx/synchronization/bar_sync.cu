/* demo-meta
{
  "id": "sm80.ptx.synchronization.bar_sync",
  "title": "Named CTA barrier",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "bar.sync"
  ],
  "variants": [],
  "knowledge_points": [
    "bar.sync waits for its specified participating threads and orders their shared writes."
  ],
  "prerequisites": [
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ],
  "warp_reason": "Two warps participate in one named barrier."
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

#define BAR_SYNC(id, threads) asm volatile("bar.sync %0, %1;" ::"n"(id), "n"(threads) : "memory")

__global__ void bar_sync_kernel(int* out) {
    __shared__ int data[64];
    data[threadIdx.x] = threadIdx.x;
    // 编号 1 的 named barrier 等待指定的 64 个线程, 并对它们的内存访问建立顺序.
    BAR_SYNC(1, 64);
    out[threadIdx.x] = data[(threadIdx.x + 32) % 64];
}

int main() {
    int* device = nullptr;
    int host[64]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    bar_sync_kernel<<<1, 64>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i + 32) % 64; });
    CUDA_CHECK(cudaFree(device));
}
