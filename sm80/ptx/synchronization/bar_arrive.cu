/* demo-meta
{
  "id": "sm80.ptx.synchronization.bar_arrive",
  "title": "Split CTA named barrier",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": true,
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

// bar.arrive id, threads: 到达指定 CTA barrier 后继续执行, id 为 barrier 编号, threads 为参与线程总数.
#define BAR_ARRIVE(id, threads) asm volatile("bar.arrive %0, %1;" ::"n"(id), "n"(threads) : "memory")

// bar.sync id, threads: 到达并等待指定 CTA barrier 完成, 两个参数与 bar.arrive 的含义相同.
#define BAR_SYNC(id, threads) asm volatile("bar.sync %0, %1;" ::"n"(id), "n"(threads) : "memory")

__global__ void bar_arrive_kernel(const int* in, int* out) {
    __shared__ int s[32];
    // 每个 CTA 有 16 个 named barrier, 编号为 0~15.
    // BAR_ARRIVE(1, 64) 和 BAR_SYNC(1, 64)
    // 第一个参数选中 barrier 编号 1,
    // 第二个参数 64 指定本轮同步需要 64 个线程到达 (两个 warp).
    if (threadIdx.x < 32) {
        // producer warp (T0~T31) 写入 shared memory, 之后到达 barrier 发布数据.
        s[threadIdx.x] = in[threadIdx.x];
        // BAR_ARRIVE(1, 64): 第一个 warp 贡献 32 个到达, 到达后无需等待 consumer warp.
        BAR_ARRIVE(1, 64);
    } else {
        // consumer warp (T32~T63) 贡献另外 32 个到达, BAR_SYNC 等待总数达到 64 后才返回.
        BAR_SYNC(1, 64);
        // barrier 为生产者写入与消费者读取建立顺序, T32 读取 T0 写入的 1, T63 读取 T31 写入的 32.
        out[threadIdx.x - 32] = s[threadIdx.x - 32];
    }
}
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    bar_arrive_kernel<<<1, 64>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 1; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
