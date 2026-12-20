/* demo-meta
{
  "id": "sm80.ptx.synchronization.bar_arrive",
  "title": "Split CTA named barrier",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "bar.arrive"
  ],
  "variants": [],
  "knowledge_points": [
    "A producer warp arrives without waiting; consumer warp waits for both warps before reading shared payload."
  ],
  "prerequisites": [
    "sm80.ptx.synchronization.bar_sync"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ],
  "warp_reason": "Producer and consumer each occupy one warp."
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

#define BAR_ARRIVE(id, threads) asm volatile("bar.arrive %0, %1;" ::"n"(id), "n"(threads) : "memory")
#define BAR_SYNC(id, threads) asm volatile("bar.sync %0, %1;" ::"n"(id), "n"(threads) : "memory")

__global__ void bar_arrive_kernel(int* out) {
    __shared__ int s[32];
    if (threadIdx.x < 32) {
        s[threadIdx.x] = threadIdx.x + 1;
        // 第一个 warp 到达 barrier 1 后直接继续执行, 不等待其他线程.
        BAR_ARRIVE(1, 64);
    } else {
        // consumer warp 等待所有 64 个参与线程到达该 barrier.
        BAR_SYNC(1, 64);
        out[threadIdx.x - 32] = s[threadIdx.x - 32];
    }
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    bar_arrive_kernel<<<1, 64>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 1; });
    CUDA_CHECK(cudaFree(device));
}
