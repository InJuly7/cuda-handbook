/* demo-meta
{
  "id": "sm90.combination.async.mbarrier_ring",
  "title": "Two-stage barrier ring with phase reuse",
  "stage": "sm90",
  "kind": "combination",
  "topic": "async",
  "target": "sm_90",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Double buffer with per-slot phase parity: prefetch the next tile before waiting, then finish all warp reads before reuse."
  ],
  "prerequisites": [
    "sm90.ptx.async.fence_proxy_global",
    "sm90.ptx.synchronization.mbarrier_test_parity"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>

// CUDA_CHECK(call): 检查 CUDA Runtime API 的调用结果.
// 执行 call 一次, 若返回值不是 cudaSuccess, 则打印文件名, 行号和错误信息并退出程序.
// call: 返回 cudaError_t 的 CUDA Runtime API 调用表达式.
#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// mbarrier.init.shared.b64 [addr], 1: 初始化当前 CTA 的屏障.
// 在 addr 处开始第 0 轮, 预期和剩余到达次数均设为 1, 事务计数清零.
// addr (%0, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// count (%1, "n"): 32 位立即数, 本实验取 1, 只等当前 CTA 的 T0 到达一次.
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
// mbarrier.arrive.expect_tx.shared::cta.b64 _, [addr], bytes: 向当前 CTA 的屏障报告一次到达并登记预期字节数.
// 将 addr 处屏障的剩余到达次数减 1, 事务计数增加 bytes, 用 _ 丢弃状态令牌.
// addr (%0, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// bytes (%1, "r"): 32 位输入, 本次登记的预期传输字节数.
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes) : "memory")
// mbarrier.try_wait.parity.shared.b64 p, [addr], phase: 尝试等待目标轮次完成.
// 检查 addr 处由 phase 指定的轮次是否完成, 指令可短暂挂起调用线程. selp.u32 将谓词 p 转为 done = p ? 1 : 0.
// done (%0, "=r"): 32 位输出, 0 表示该轮次尚未确认. 1 表示指定轮次已完成.
// addr (%1, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// phase (%2, "r"): 32 位输入, 目标轮次的奇偶位, 每个槽首次使用取 0, 第二次使用取 1.
#define MBARRIER_WAIT(done, addr, phase)                                                               \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" \
                 : "=r"(done)                                                                          \
                 : "r"(addr), "r"(phase)                                                               \
                 : "memory")
// fence.proxy.async.shared::cta: 在本 CTA 的共享内存上建立跨 proxy 的访问顺序.
// 让 async proxy 看到屏障的初始状态, 并让 generic proxy 对槽的读取先于 async proxy 对该槽的下一次写入.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// fence.proxy.async.global: 在全局内存上建立跨 proxy 的访问顺序.
// 当前线程通过 generic proxy 写入 out[128..255] 中的元素后, 让 async proxy 看到这些写入.
#define FENCE_PROXY_ASYNC_GLOBAL() asm volatile("fence.proxy.async.global;" ::: "memory")
// cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [dst], [src], 128, [bar]: 从全局内存异步搬运 128 字节到共享内存.
// 将 src 处的 32 个 int 异步复制到 dst, 写入完成后硬件将 bar 处屏障的事务计数减 128.
// dst (%0, "r"): 当前 CTA 共享内存中目标槽的 32 位地址, 需 16 字节对齐.
// src (%1, "l"): 全局内存中源 tile 的 64 位地址, 需 16 字节对齐.
// bar (%2, "r"): 当前 CTA 共享内存中目标槽对应屏障的 32 位地址, 需 8 字节对齐.
#define BULK_G2S(dst, src, bar) \
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],128,[%2];" ::"r"(dst), "l"(src), "r"(bar) : "memory")
__global__ void mbarrier_ring_kernel(const int* in, int* out) {
    __shared__ __align__(16) int slots[2][32];
    __shared__ __align__(8) unsigned long long bars[2];
    int lane = threadIdx.x;
    // 先把 4 个 tile 写入 out[128..255], 供异步搬运读取.
    constexpr int tiles = 4;
    for (int tile = 0; tile < tiles; ++tile) out[128 + tile * 32 + lane] = in[tile * 32 + lane];
    FENCE_PROXY_ASYNC_GLOBAL();
    __syncwarp();
    if (lane < 2) {
        MBARRIER_INIT(static_cast<unsigned>(__cvta_generic_to_shared(&bars[lane])), 1);
        FENCE_PROXY_ASYNC_SHARED();
    }
    __syncwarp();

    auto prefetch = [&](int tile) {
        int slot = tile % 2;
        unsigned slot_mbarrier_addr = static_cast<unsigned>(__cvta_generic_to_shared(&bars[slot]));
        unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(slots[slot]));
        MBARRIER_EXPECT(slot_mbarrier_addr, 128);
        BULK_G2S(dst, out + 128 + tile * 32, slot_mbarrier_addr);
    };

    // T0 先启动 tile 0. 每轮提前搬运下一块, 最后一轮只消费 tile 3.
    if (lane == 0) prefetch(0);
    for (int tile = 0; tile < tiles; ++tile) {
        if (lane == 0 && tile + 1 < tiles) prefetch(tile + 1);

        // 当前 (slot, phase) 依次为 (0,0), (1,0), (0,1), (1,1).
        // 全 warp 只等待当前槽, 另一槽的搬运可与当前槽的读取和写回重叠.
        int slot = tile % 2;
        int phase = (tile / 2) % 2;
        unsigned slot_mbarrier_addr = static_cast<unsigned>(__cvta_generic_to_shared(&bars[slot]));
        unsigned done;
        do {
            MBARRIER_WAIT(done, slot_mbarrier_addr, phase);
        } while (!done);
        // 相邻 lane 交换元素. 所有 lane 读完后, T0 才能在下一轮用 tile + 2 覆盖此槽.
        out[tile * 32 + lane] = slots[slot][lane ^ 1];
        FENCE_PROXY_ASYNC_SHARED();
        __syncwarp();
    }
}
int main() {
    int host[256]{}, *device = nullptr;
    int host_in[128];
    for (int i = 0; i < 128; ++i) host_in[i] = i / 32 * 100 + i % 32;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    mbarrier_ring_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(128, [&](int i) { return host[i] == 100 * (i / 32) + (i % 32 ^ 1); });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
