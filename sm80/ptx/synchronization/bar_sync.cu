/* demo-meta
{
  "id": "sm80.ptx.synchronization.bar_sync",
  "title": "Named CTA barrier",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "bar.sync"
  ],
  "variants": [
    "barrier.sync"
  ],
  "knowledge_points": [
    "Two disjoint pairs of warps synchronize using separate named barriers with a count of 64, then all four warps synchronize using a count of 128. Shared-memory exchange is verified at both scopes."
  ],
  "prerequisites": [
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ],
  "warp_reason": "Four warps form two independent two-warp groups in one CTA."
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

// bar.sync id, threads: 到达并等待 CTA (Cooperative Thread Array, 即 block) 内的指定 barrier 完成.
// id 为 barrier 编号, 每个 CTA 有 16 个编号 (0~15), 同时使用的独立 barrier 需要不同的编号.
// threads 为本轮参与同步的线程总数, 必须是 warpSize 的整数倍; 具体哪些 warp 参与由控制流决定.
// bar.sync 等价于 barrier.sync.aligned. 整个 CTA 的线程一致执行该同步.
// "n"(id), "n"(threads): 两个操作数都是编译期整数常量. "memory" 约束编译器的访存优化.
#define BAR_SYNC(id, threads) asm volatile("bar.sync %0, %1;" ::"n"(id), "n"(threads) : "memory")

// barrier.sync 不带 .aligned, 支持 SM80 上不同 warp 按控制流参与各自的 barrier.
#define BARRIER_SYNC(id, threads) asm volatile("barrier.sync %0, %1;" ::"n"(id), "n"(threads) : "memory")

__global__ void bar_sync_kernel(const int* in, int* out) {
    __shared__ int data[128];
    int tid = threadIdx.x;
    int warp_id = tid / warpSize;
    data[tid] = in[tid];

    // 4 个 warp 分成两组, 分别使用编号 1 和 2 的 barrier.
    // warp 0 (T0~T31)  + warp 1 (T32~T63)  -> barrier 1, 等待 64 个线程.
    // warp 2 (T64~T95) + warp 3 (T96~T127) -> barrier 2, 等待 64 个线程.
    if (warp_id < 2) {
        BARRIER_SYNC(1, 64);
    } else {
        BARRIER_SYNC(2, 64);
    }
    // 每组 barrier 完成后, 组内两个 warp 的 shared memory 写入对彼此可见.
    // warp 0 <--> warp 1, warp 2 <--> warp 3.
    // T0 读取 T32 写入的 32, T64 读取 T96 写入的 96.
    out[tid] = data[tid ^ 32];

    // 使用编号 3 的 barrier, 等待整个 block 的 128 个线程到达.
    BAR_SYNC(3, 128);
    // 现在可以跨组读取数据, warp 0 <--> warp 2, warp 1 <--> warp 3.
    // T0 读取 T64 写入的 64, T32 读取 T96 写入的 96.
    out[128 + tid] = data[tid ^ 64];
}

int main() {
    int* device = nullptr;
    int host[2][128]{};
    int host_in[128];
    for (int i = 0; i < 128; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    bar_sync_kernel<<<1, 128>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host[0], [](int i) { return i ^ 32; });
    verify::generated(host[1], [](int i) { return i ^ 64; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
