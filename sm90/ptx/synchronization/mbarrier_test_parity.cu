/* demo-meta
{
  "id": "sm90.ptx.synchronization.mbarrier_test_parity",
  "title": "Nonblocking mbarrier.test_wait parity",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_90",
  "learned": true,
  "primitives": [
    "mbarrier.test_wait.parity"
  ],
  "variants": [],
  "knowledge_points": [
    "Test-wait can observe an unfinished phase without blocking and then report the completed phase after arrival."
  ],
  "prerequisites": [
    "sm90.ptx.synchronization.mbarrier_parity"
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
// bytes (%1, "r"): 32 位整数寄存器, 新增的预期字节数, 此处仅定义该宏.
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes) : "memory")
// mbarrier.try_wait.parity.shared.b64 p, [addr], phase: 尝试等待目标轮次完成.
// 检查 addr 处由 phase 指定的轮次是否完成, 可能短暂挂起调用线程. selp.u32 将谓词 p 转为 done = p ? 1 : 0.
// done (%0, "=r"): 32 位输出, 0 表示尚未确认完成, 需重试. 1 表示指定轮次已完成.
// addr (%1, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// phase (%2, "r"): 32 位输入, 取目标轮次的最低位 (0 或 1), 只查询当前轮或刚完成的上一轮.
#define MBARRIER_WAIT(done, addr, phase)                                                               \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" \
                 : "=r"(done)                                                                          \
                 : "r"(addr), "r"(phase)                                                               \
                 : "memory")
// fence.proxy.async.shared::cta: 发布调用线程对共享内存的写入.
// 使当前线程通过 generic proxy 完成的写入对 async proxy 可见. 只有 T0 执行普通到达和查询, 无需调用此宏.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// mbarrier.test_wait.parity.shared::cta.b64 p, [addr], phase: 立即查询屏障是否完成.
// 查询 addr 处由 phase 指定的轮次并立即返回, try_wait 才可能短暂挂起线程. selp.u32 将谓词 p 转为 done = p ? 1 : 0.
// done (%0, "=r"): 32 位输出, 0 表示尚未确认完成, 需重试. 1 表示指定轮次已完成.
// addr (%1, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// phase (%2, "r"): 32 位输入, 取目标轮次的最低位 (0 或 1), 只查询当前轮或刚完成的上一轮.
#define MBARRIER_TEST(done, addr, phase)                                                                     \
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" \
                 : "=r"(done)                                                                                \
                 : "r"(addr), "r"(phase)                                                                     \
                 : "memory")
// mbarrier.arrive.shared.b64 _, [addr]: 向当前 CTA 的屏障报告一次到达.
// 将 addr 处屏障的剩余到达次数减 1, 用 _ 丢弃状态令牌. 没有未完成的事务, 最后一次到达触发换轮.
// addr (%0, "r"): CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
#define MBARRIER_ARRIVE(addr) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(addr) : "memory")
__global__ void mbarrier_test_parity_kernel(int* out) {
    __shared__ __align__(8) unsigned long long b;
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(&b));
    int i = threadIdx.x;
    if (i == 0) {
        MBARRIER_INIT(a, 1);
        // T0 始终查询第 0 轮. arrive 使 pending 从 1 减到 0, 换轮后又恢复为 1.
        // Time ->      | init | test(0) | arrive  | test(0) succeeds
        // -------------+------+---------+---------+-----------------
        // phase        | 0    | 0       | 0 -> 1  | 1
        // pending      | 1    | 1       | 1->0->1 | 1
        // done         | -    | 0       | 0       | 1
        // MBARRIER_TEST(...,0) 第一次查询 phase0 时计数仍为 1, 所以 done=0, out[0]=0.
        unsigned done;
        MBARRIER_TEST(done, a, 0);
        out[0] = done;
        MBARRIER_ARRIVE(a);
        // 保留原来的 parity=0.
        // 若这里改传 1, T0 会等到第 1 轮完成, 但 T0 不会再次调用 MBARRIER_ARRIVE.
        do {
            MBARRIER_TEST(done, a, 0);
        } while (!done);
        // 循环结束时 done=1, 最终输出为 [0,1].
        out[1] = done;
    }
}
int main() {
    int host[2]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    mbarrier_test_parity_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    const int ref[] = {0, 1};
    verify::equal(host, ref);

    CUDA_CHECK(cudaFree(device));
}
