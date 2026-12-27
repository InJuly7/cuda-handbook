/* demo-meta
{
  "id": "sm90.ptx.async.fence_proxy_global",
  "title": "Async proxy fence for global data",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_90",
  "learned": true,
  "primitives": [
    "fence.proxy.async.global"
  ],
  "variants": [],
  "knowledge_points": [
    "Generic global writes become visible to a subsequent bulk asynchronous global-to-shared transfer."
  ],
  "prerequisites": [
    "sm90.ptx.async.bulk_load"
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

// mbarrier.init.shared.b64 [addr], count: 初始化共享内存中的屏障.
// 在 addr 处开始第 0 轮, 将预期和剩余到达次数都设为 count, 事务计数清零.
// addr (%0, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// count (%1, "n"): 每轮预期到达次数, 编译期整数常量, 传入 1.
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
// mbarrier.arrive.expect_tx.shared::cta.b64 _, [addr], bytes: 在调用线程所在 CTA 的屏障上登记到达和预期传输量.
// 将 addr 处屏障的剩余到达次数减 1, 同时给 tx-count 加上 bytes. 两项都归零后屏障才进入下一轮. _ 丢弃状态令牌.
// addr (%0, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// bytes (%1, "r"): 32 位整数寄存器, 新增的预期字节数, 传入 128 B.
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes) : "memory")
// mbarrier.try_wait.parity.shared.b64 p, [addr], phase: 尝试等待目标轮次完成.
// 检查 addr 处由 phase 指定的轮次是否完成, 指令可短暂挂起调用线程. selp.u32 将谓词 p 转为 done = p ? 1 : 0.
// done (%0, "=r"): 32 位输出, 0 表示尚未确认完成, 需重试. 1 表示指定轮次已完成.
// addr (%1, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// phase (%2, "r"): 32 位输入, 取目标轮次的最低位 (0 或 1), 只查询当前轮或刚完成的上一轮.
#define MBARRIER_WAIT(done, addr, phase)                                                               \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" \
                 : "=r"(done)                                                                          \
                 : "r"(addr), "r"(phase)                                                               \
                 : "memory")
// fence.proxy.async.shared::cta: 发布调用线程对共享内存的写入.
// 使当前线程通过 generic proxy 完成的屏障初始化对后续 async proxy 访问可见.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// fence.proxy.async.global: 发布调用线程对全局内存的写入.
// 每个线程使自己先前通过 generic proxy 写入的全局数据对 async proxy 可见. 后续 warp 同步确保所有线程都执行完栅栏.
#define FENCE_PROXY_ASYNC_GLOBAL() asm volatile("fence.proxy.async.global;" ::: "memory")
// cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [dst], [src], 128, [bar]: 异步加载 128 B 数据.
// 从全局内存 src 连续读取 32 个 int 并写入共享内存 dst, 完成后将 bar 的事务计数减去 128 B.
// dst (%0, "r"): CTA 共享内存中目标区域的 32 位首地址, 需 16 字节对齐.
// src (%1, "l"): 全局内存中源区域的 64 位首地址, 需 16 字节对齐.
// bar (%2, "r"): CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
#define BULK_G2S(dst, src, bar) \
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],128,[%2];" ::"r"(dst), "l"(src), "r"(bar) : "memory")
__global__ void fence_proxy_global_kernel(const int* in, int* out) {
    __shared__ __align__(16) int tile[32];
    __shared__ __align__(8) unsigned long long mbarrier;
    int i = threadIdx.x;
    // T0~T31 各自通过 generic proxy 写入一个 int, out[32..63] = [3,7,11,...,127].
    out[32 + i] = in[i];
    // 每个线程将自己写入的 out[32 + i] 发布给 async proxy.
    FENCE_PROXY_ASYNC_GLOBAL();
    // T0 等其余 31 个线程都执行完 global proxy fence, 再发起覆盖全部 32 个 int 的拷贝.
    __syncwarp();
    unsigned mbarrier_addr = static_cast<unsigned>(__cvta_generic_to_shared(&mbarrier));
    if (i == 0) {
        // 只有 T0 到达一次, 因此第 0 轮的 pending=1, tx-count=0.
        MBARRIER_INIT(mbarrier_addr, 1);
        // T0 将共享内存中的 mbarrier 初始化结果从 generic proxy 发布给 async proxy.
        FENCE_PROXY_ASYNC_SHARED();
        // T0 报告一次到达并登记 32 * sizeof(int) = 128 B, pending 从 1 减到 0, tx-count 从 0 增到 128.
        MBARRIER_EXPECT(mbarrier_addr, 128);
        unsigned tile_addr = __cvta_generic_to_shared(tile);
        // T0 通过 async proxy 将 out[32..63] 拷贝到 tile[0..31], 完成后硬件将 tx-count 从 128 减到 0.
        BULK_G2S(tile_addr, out + 32, mbarrier_addr);
        unsigned done;
        // T0 用 parity=0 等待第 0 轮完成. pending 和 tx-count 都归零后, 屏障进入下一轮.
        do {
            MBARRIER_WAIT(done, mbarrier_addr, 0);
        } while (!done);
    }
    // T1~T31 在这里等 T0 确认拷贝完成, 再一起读取 tile.
    __syncwarp();
    // i ^ 1 翻转线程编号的最低位, T0 读 tile[1], T1 读 tile[0], 依此类推.
    // 相邻两个线程交换数据后写回 out[0..31] = [7,3,15,11,...,127,123].
    out[i] = tile[i ^ 1];
}
int main() {
    int host[64]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = 4 * i + 3;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fence_proxy_global_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return host[i] == 4 * (i ^ 1) + 3; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
