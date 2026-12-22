/* demo-meta
{
  "id": "sm90.ptx.synchronization.mbarrier_parity",
  "title": "mbarrier phase parity",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "mbarrier.try_wait.parity"
  ],
  "variants": [],
  "knowledge_points": [
    "Repeated arrivals complete consecutive phases; try_wait.parity tests the old parity."
  ],
  "prerequisites": [
    "sm80.ptx.synchronization.mbarrier_arrive"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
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

// mbarrier.init.shared.b64 [addr],count 初始化 8 字节对齐的 shared barrier, phase 从 0 开始, pending arrival=count.
// "r" 传入 32 位 shared 地址, "n" 传入立即数 count.
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
// mbarrier.arrive 将当前 phase 的到达计数减 1; _ 丢弃 64 位 state token.
#define MBARRIER_ARRIVE_NO_STATE(addr) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(addr) : "memory")
// mbarrier.try_wait.parity p,[addr],phase 检查指定 parity 的 phase 是否完成, 可短暂挂起调用线程.
// selp 将谓词 p 转为 0/1; "=r" 输出 32 位结果, "r" 输入 shared 地址和 parity.
#define MBARRIER_TRY_WAIT_PARITY(done, addr, phase)                        \
    asm volatile(                                                          \
        "{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2;" \
        " selp.u32 %0, 1, 0, p; }"                                         \
        : "=r"(done)                                                       \
        : "r"(addr), "r"(phase)                                            \
        : "memory")

__global__ void mbarrier_parity_kernel(int* out) {
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ int shared[32];
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    if (threadIdx.x == 0) MBARRIER_INIT(addr, 32);
    __syncwarp();
    // 每轮 32 个 lane 各 arrive 一次, 完成后 barrier 自动推进 phase 并重置到达计数.
    // phase=0,1 依次等待两个阶段, 读完 shared 后 warp 同步才能复用它.
    for (int phase = 0; phase < 2; ++phase) {
        shared[threadIdx.x] = 100 * phase + threadIdx.x;
        MBARRIER_ARRIVE_NO_STATE(addr);
        unsigned done;
        do {
            MBARRIER_TRY_WAIT_PARITY(done, addr, phase);
        } while (!done);
        out[phase * 32 + threadIdx.x] = shared[threadIdx.x ^ 1];
        __syncwarp();
    }
}

int main() {
    int* device = nullptr;
    int host[64]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    mbarrier_parity_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i / 32) * 100 + ((i % 32) ^ 1); });
    CUDA_CHECK(cudaFree(device));
}
