/* demo-meta
{
  "id": "sm90.combination.async.warp_specialized_pipeline",
  "title": "Warp-specialized producer and consumer ring",
  "stage": "sm90",
  "kind": "combination",
  "topic": "async",
  "target": "sm_90",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A producer warp issues bulk copies into alternating slots while a consumer warpgroup waits for ready parity and returns the slot through a second barrier."
  ],
  "prerequisites": [
    "sm90.combination.async.mbarrier_ring",
    "sm80.ptx.synchronization.named_warpgroup_barrier"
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

// CUDA_CHECK(call): 检查 CUDA Runtime API 的返回值.
// 执行 call 一次, 失败时打印文件名, 行号和错误信息并退出程序.
// call: 返回 cudaError_t 的 CUDA Runtime API 调用表达式.
#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// mbarrier.init.shared.b64 [addr], 1: 初始化每轮只需一次到达的屏障.
// 在 addr 处开始第 0 轮, 将预期和剩余到达次数设为 1, 事务计数清零.
// addr (%0, "r"): CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
#define MBARRIER_INIT(addr) asm volatile("mbarrier.init.shared.b64 [%0],1;" ::"r"(addr) : "memory")
// mbarrier.arrive.expect_tx.shared.b64 _, [addr], bytes: 登记一次到达和预期传输量.
// 将 addr 处屏障的剩余到达次数减 1, 事务计数加上 bytes. 两项均归零后本轮完成.
// addr (%0, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// bytes (%1, "r"): 32 位整数寄存器, 表示新增的预期传输字节数.
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],%1;" ::"r"(addr), "r"(bytes) : "memory")
// mbarrier.arrive.shared.b64 _, [addr]: 登记一次到达.
// 将 addr 处屏障的剩余到达次数减 1, 不等待本轮完成. _ 丢弃状态令牌.
// addr (%0, "r"): CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
#define MBARRIER_ARRIVE(addr) asm volatile("mbarrier.arrive.shared.b64 _,[%0];" ::"r"(addr) : "memory")
// mbarrier.try_wait.parity.shared.b64 p, [addr], phase: 尝试等待目标轮次完成.
// 检查 addr 处由 phase 指定的轮次是否完成, 指令可短暂挂起调用线程. selp.u32 将谓词 p 转为 done = p ? 1 : 0.
// done (%0, "=r"): 32 位输出, 0 表示该轮次尚未确认. 1 表示指定轮次已完成.
// addr (%1, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// phase (%2, "r"): 32 位输入, 目标轮次的奇偶位, 每个槽首次使用取 0, 第二次使用取 1.
#define MBARRIER_WAIT(done, addr, phase) \
    asm volatile("{.reg .pred p;mbarrier.try_wait.parity.shared.b64 p,[%1],%2;selp.u32 %0,1,0,p;}" : "=r"(done) : "r"(addr), "r"(phase) : "memory")
// fence.proxy.async.shared::cta: 发布调用线程对 CTA 共享内存的写入.
// 使调用线程此前通过 generic proxy 的写入对后续 async proxy 访问可见.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [dst], [src], 128, [bar]: 异步搬运 128 B.
// 从全局内存 src 复制 128 B 到共享内存 dst, 完成后将 bar 处屏障的事务计数减去 128 B.
// dst (%0, "r"): CTA 共享内存中目标区域的 32 位地址, 需 16 字节对齐.
// src (%1, "l"): 全局内存中源区域的 64 位地址, 需 16 字节对齐.
// bar (%2, "r"): CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
#define BULK_G2S(dst, src, bar) \
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],128,[%2];" ::"r"(dst), "l"(src), "r"(bar) : "memory")
// barrier.cta.sync barrier_id, count: 在 CTA 内同步指定数量的线程.
// __syncthreads() 通常用 barrier 0, 0号屏障. 0~15均为合法输入
// 参与线程在编号为 barrier_id 的屏障上等待, 直到 count 个线程全部到达.
// barrier_id (%0, "n"): 32 位编译期立即数, 屏障编号为 0..15.
// count (%1, "n"):      32 位编译期立即数, 参与线程数须为 32 的正整数倍.
#define BAR_CTA_SYNC(barrier_id, count) asm volatile("barrier.cta.sync %0, %1;" ::"n"(barrier_id), "n"(count) : "memory")

__global__ void warp_specialized_pipeline_kernel(const int* input, int* out) {
    // 两个共享内存槽交替使用. 每个槽存放 32 个 int, mbarrier1[slot] 通知可读, mbarrier2[slot] 通知可覆盖.
    __shared__ __align__(16) int slots[2][32];
    __shared__ __align__(8) unsigned long long mbarrier1[2], mbarrier2[2];
    int t = threadIdx.x;
    // T0 和 T1 分别初始化槽 0 和槽 1 的屏障, 并让异步搬运引擎看到初始化结果.
    if (t < 2) {
        unsigned mbarrier1_addr = static_cast<unsigned>(__cvta_generic_to_shared(&mbarrier1[t]));
        MBARRIER_INIT(mbarrier1_addr);
        unsigned mbarrier2_addr = static_cast<unsigned>(__cvta_generic_to_shared(&mbarrier2[t]));
        MBARRIER_INIT(mbarrier2_addr);
        FENCE_PROXY_ASYNC_SHARED();
    }
    // 所有线程同步, 确保两个槽的屏障均已初始化.
    __syncthreads();
    // 双缓冲时序图. 横向是一种可能的执行顺序, 每列表示一段时间, 不要求各线程同时推进.
    // A0/A1 表示 mbarrier1[0/1] (可读),
    // B0/B1 表示 mbarrier2[0/1] (可覆盖).
    // p0/p1 表示等待的轮次奇偶值.
    // issue n: T128 在 A 上登记 128 B 并发起 tile n 的搬运. copy n 完成后, 对应的 A 才完成本轮.
    // use n: T0~T31 读取 tile n 并写回结果,
    // T0~T127 执行 BAR_CTA_SYNC(1, 128), 随后 T0 在 B 上到达.
    //
    // clang-format off
    // Time ->      | 1            | 2            | 3            | 4            | 5            | 6            | 7            | 8            | 9
    // -------------+--------------+--------------+--------------+--------------+--------------+--------------+--------------+--------------+-------------
    // T128         | issue 0      | issue 1      | wait B0(p0)  | issue 2      | wait B1(p0)  | issue 3      | -            | -            | -
    // bulk -> A    | copy 0       | A0(p0) done  | copy 1       | A1(p0) done  | copy 2       | A0(p1) done  | copy 3       | A1(p1) done  | -
    // T0..T127     | wait A0(p0)  | wait A0(p0)  | use 0        | wait A1(p0)  | use 1        | wait A0(p1)  | use 2        | wait A1(p1)  | use 3
    // T0 -> B      | -            | -            | B0(p0) done  | -            | B1(p0) done  | -            | B0(p1) done  | -            | B1(p1) done
    // clang-format on
    //
    // 第 3 列: 搬运 tile 1 时可同时读取 tile 0. T128 等 B0(p0) 完成后, 才能在第 4 列发起 tile 2 覆盖槽 0.
    // 第 5 列: 同理, T128 等 B1(p0) 完成后才能复用槽 1. 最后两个 tile 读完后, 两个槽都不再复用.
    // 生产者 warp 中只有 T128 发起搬运, T129~T159 不参与后续流水线.
    // tile 0, 1 首次写入槽 0, 1 (wait_phase = 0). tile 2, 3 依次复用这两个槽 (wait_phase = 1).
    if (t == 128) {
        for (int tile = 0; tile < 4; ++tile) {
            int slot = tile % 2, wait_phase = tile / 2;
            unsigned mbarrier2_addr = static_cast<unsigned>(__cvta_generic_to_shared(&mbarrier2[slot]));
            // 首次写入无需等待.
            // 复用 slot 前, T128 等待 T0 在 mbarrier2[slot] 上登记上一轮的到达, 避免覆盖未读完的数据.
            if (tile >= 2) {
                unsigned done;
                do {
                    // done <- phase != (wait_phase - 1)
                    MBARRIER_WAIT(done, mbarrier2_addr, wait_phase - 1);
                } while (!done);
            }
            // T128 在 mbarrier1[slot] 上登记一次到达和 128 B. 从 input[32 * tile] 开始的 32 个 int 全部写入槽后, 本轮 mbarrier1 完成.
            unsigned mbarrier1_addr = static_cast<unsigned>(__cvta_generic_to_shared(&mbarrier1[slot]));
            MBARRIER_EXPECT(mbarrier1_addr, 128);
            BULK_G2S(static_cast<unsigned>(__cvta_generic_to_shared(slots[slot])), input + 32 * tile, mbarrier1_addr);
        }
    }
    // T0~T127 组成消费者 warpgroup, 4 个 warp 都参与每轮等待和同步.
    if (t < 128) {
        for (int tile = 0; tile < 4; ++tile) {
            int slot = tile % 2, wait_phase = tile / 2;
            unsigned mbarrier1_addr = static_cast<unsigned>(__cvta_generic_to_shared(&mbarrier1[slot]));
            // T0~T127 各自等待 mbarrier1[slot] 的当前轮完成.
            unsigned done;
            do {
                MBARRIER_WAIT(done, mbarrier1_addr, wait_phase);
            } while (!done);
            // 只有 T0~T31 读取数据, t ^ 1 交换相邻下标 (0 与 1, 2 与 3 等).
            if (t < 32) out[32 * tile + t] = 2 * slots[slot][t ^ 1];
            // T0~T127 在 CTA 命名屏障 1 上会合, 确保 warp0 读取结束
            BAR_CTA_SYNC(1, 128);
            // T0 通过 mbarrier2[slot] 通知 T128 可以复用该槽.
            if (t == 0) {
                unsigned mbarrier2_addr = static_cast<unsigned>(__cvta_generic_to_shared(&mbarrier2[slot]));
                MBARRIER_ARRIVE(mbarrier2_addr);
            }
        }
    }
}
int main() {
    int h[128], result[128]{};
    for (int i = 0; i < 128; ++i) h[i] = i + 1;
    int *p = nullptr, *q = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(h)));
    CUDA_CHECK(cudaMalloc(&q, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(p, h, sizeof(h), cudaMemcpyHostToDevice));
    warp_specialized_pipeline_kernel<<<1, 160>>>(p, q);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, q, sizeof(result), cudaMemcpyDeviceToHost));
    // 输入从 1 开始递增, 相邻元素交换后乘 2, 输出依次为 4, 2, 8, 6, ..., 256, 254.
    verify::generated(result, [](int i) { return 2 * ((i ^ 1) + 1); });
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(q));
}
