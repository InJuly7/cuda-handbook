/* demo-meta
{
  "id": "sm90.ptx.synchronization.mbarrier_parity",
  "title": "mbarrier phase parity",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_90",
  "learned": true,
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

// mbarrier.init.shared.b64 [addr],count 初始化位于 shared 中的 64 位屏障对象, 地址要求 8 字节对齐.
// 初始 phase=0, 用输入 count 初始化 expected arrival count 和 pending arrival count.
// 每轮完成时自动推进 phase, 用预期到达次数重置下一轮的剩余到达次数.
// %0=addr ("r", 32 位 shared 地址), %1=count ("n", 编译期立即数).
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
// mbarrier.arrive 当前轮的 pending arrival 减 1, 返回该轮的 64 位状态 token, _ 表示不保存 token.
// 最后一次 arrive 使计数归零, 完成当前轮并将 phase 推进, 屏障可重复使用.
#define MBARRIER_ARRIVE_NO_STATE(addr) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(addr) : "memory")

// parity 奇偶性
// mbarrier.try_wait.parity p,[addr],phase 等待由 parity (phase%2, 0 或 1) 标识的一轮完成.
// 可短暂挂起线程, 若该轮尚未完成可返回 p=false, 因此需要循环重试; p=true 时该轮的数据可读.
// selp 将谓词 p 转为 done = p ? 1 : 0, %0=done ("=r"), %1=addr ("r"), %2=phase ("r").
#define MBARRIER_TRY_WAIT_PARITY(done, addr, phase)                        \
    asm volatile(                                                          \
        "{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2;" \
        " selp.u32 %0, 1, 0, p; }"                                         \
        : "=r"(done)                                                       \
        : "r"(addr), "r"(phase)                                            \
        : "memory")

__global__ void mbarrier_parity_kernel(const int* in, int* out) {
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ int shared[32];
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    // T0 初始化一个屏障供 32 个 lane 共用, __syncwarp 等待对象初始化完成.
    if (threadIdx.x == 0) MBARRIER_INIT(addr, 32);
    __syncwarp();
    // 轮次    parity    写入 shared               arrival 变化       wait 等待
    // phase0    0       [0,1,...,31]              32 -> 0 -> 32     phase0 完成
    // phase1    1       [100,101,...,131]         32 -> 0 -> 32     phase1 完成
    for (int phase = 0; phase < 2; ++phase) {
        shared[threadIdx.x] = in[phase * 32 + threadIdx.x];
        // 每个 lane 先写入自己的元素, 再报告一次到达. 全部 32 次到达后当前轮才完成.
        MBARRIER_ARRIVE_NO_STATE(addr);
        unsigned done;
        do {
            MBARRIER_TRY_WAIT_PARITY(done, addr, phase);
        } while (!done);
        // wait 成功后可以读其他 lane 的 shared 元素. lane^1 交换相邻 lane, 输出 [1,0,3,2,...].
        out[phase * 32 + threadIdx.x] = shared[threadIdx.x ^ 1];
        // 先等待所有 lane 读完当前轮的 shared, 避免某个 lane 提前开始下一轮而覆盖数据.
        __syncwarp();
    }
}

int main() {
    int* device = nullptr;
    int host[64]{};
    int host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = 100 * (i / 32) + i % 32;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    mbarrier_parity_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i / 32) * 100 + ((i % 32) ^ 1); });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
