/* demo-meta
{
  "id": "sm80.ptx.synchronization.named_warpgroup_barrier",
  "title": "Runtime named warpgroup barrier",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "barrier.cta.sync"
  ],
  "variants": [],
  "knowledge_points": [
    "Disjoint warpgroups synchronize their own 128 threads using different barrier ids."
  ],
  "prerequisites": [
    "sm80.ptx.synchronization.bar_sync"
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

// barrier.cta.sync id,count: CTA (thread block) 内的命名屏障, id 选择 16 个屏障中的一个 (0..15).
// count 是此屏障等待的线程数, 必须为 warp 大小 (32) 的整数倍, 参与的 warp 到达同一 id 后才能继续.
// .sync 同时保证参与者此前的内存写入对同一屏障中的其他线程可见.
// %0=id ("r", 运行时 32 位寄存器), %1=count ("n", 编译期立即数); memory clobber 约束编译器重排.
#define BAR_CTA_SYNC(id, count) asm volatile("barrier.cta.sync %0, %1;" ::"r"(id), "n"(count) : "memory")
__global__ void named_warpgroup_barrier_kernel(const int* in, int* out) {
    __shared__ int values[256];
    int i = threadIdx.x;
    int group = i / 128;
    values[i] = in[i];
    // 256 个线程组成 8 个 warp, 将连续 4 个 warp (128 个线程) 分成一组:
    // group=0: warp 0..3 (T0..T127)   -> barrier id=1, count=128
    // group=1: warp 4..7 (T128..T255) -> barrier id=2, count=128
    // 每组独立等待组内全部 128 个线程写完 values, 无需等待另一个 barrier 的线程.
    BAR_CTA_SYNC(group + 1, 128);
    // 在组内将读取位置向后偏移 33, 超出组尾后回到组首.
    // T0 读取 values[33]=34 (跨 warp), T127 读取 values[32]=33 (回绕).
    // T128 读取 values[161]=162, 仍在 group=1 的数据范围内.
    out[i] = values[group * 128 + (i + 33) % 128];
}
int main() {
    int host[256]{}, *device = nullptr;
    int host_in[256];
    for (int i = 0; i < 256; ++i) host_in[i] = i + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    named_warpgroup_barrier_kernel<<<1, 256>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i / 128 * 128 + (i + 33) % 128 + 1; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
