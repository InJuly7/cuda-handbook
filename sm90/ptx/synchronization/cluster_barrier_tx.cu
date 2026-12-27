/* demo-meta
{
  "id": "sm90.ptx.synchronization.cluster_barrier_tx",
  "title": "Remote cluster mbarrier transaction",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_90",
  "learned": true,
  "primitives": [
    "mbarrier.arrive.expect_tx.shared::cluster",
    "st.async.shared::cluster.mbarrier::complete_tx::bytes"
  ],
  "variants": [],
  "knowledge_points": [
    "A remote arrival registers four expected bytes; an asynchronous cluster store completes that transaction and releases the waiting CTA."
  ],
  "prerequisites": [
    "sm90.ptx.synchronization.cluster_barrier_remote",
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
#include <cooperative_groups.h>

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
// addr (%0, "r"): CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// count (%1, "n"): 32 位立即数, 本实验取 1, 只等对方 CTA 的 T0 到达一次.
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
// mbarrier.arrive.expect_tx.shared::cta.b64 _, [addr], bytes: 向当前 CTA 的屏障报告一次到达并登记预期字节数.
// 将 addr 处屏障的剩余到达次数减 1, 事务计数增加 bytes, 用 _ 丢弃状态令牌.
// addr (%0, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// bytes (%1, "r"): 32 位输入, 本次登记的预期传输字节数.
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes) : "memory")
// mbarrier.try_wait.parity.shared.b64 p, [addr], 0: 尝试等待目标轮次完成.
// 检查 addr 处第 0 轮是否完成, 指令可短暂挂起调用线程. selp.u32 将谓词 p 转为 done = p ? 1 : 0.
// done (%0, "=r"): 32 位输出, 0 表示该轮次尚未确认. 1 表示指定轮次已完成.
// addr (%1, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
// phase (%2, "r"): 32 位输入, 目标轮次的奇偶位, 本实验取 0, 等待第 0 轮完成.
#define MBARRIER_WAIT(done, addr, phase)                                                               \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" \
                 : "=r"(done)                                                                          \
                 : "r"(addr), "r"(phase)                                                               \
                 : "memory")
// fence.proxy.async.shared::cta: 在本 CTA 的共享内存上建立跨 proxy 的访问顺序.
// 当前线程通过 generic proxy 初始化屏障后, 让 async proxy 看到屏障的初始状态.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// mapa.shared::cluster.u32 dst, src, rank: 映射到指定 CTA 的共享内存.
// 保留 src 在源 CTA 共享内存中的偏移, 按 rank 选中对应 CTA, 把可用于远端访问的地址写入 dst.
// dst (%0, "=r"): 32 位输出, 目标 CTA 的集群共享内存地址.
// src (%1, "r"):  32 位输入, 源 CTA 共享内存中待映射对象的地址.
// rank (%2, "r"): 32 位目标 CTA 编号, 用 1 - blockIdx.x 选中对方.
#define MAPA_SHARED(dst, src, rank) asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(dst) : "r"(src), "r"(rank))
// mbarrier.arrive.expect_tx.shared::cluster.b64 _, [addr], bytes: 向另一 CTA 的屏障报告一次到达并登记预期字节数.
// 将 addr 处远端屏障的剩余到达次数减 1, 事务计数增加 bytes. 远端到达必须用 _ 丢弃状态令牌.
// addr (%0, "r"):  目标 CTA 共享内存中屏障的 32 位集群地址, 需 8 字节对齐.
// bytes (%1, "r"): 32 位输入, 本实验登记 4 字节, 对应一次 u32 异步写入.
#define MBARRIER_REMOTE_EXPECT(addr, bytes) \
    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _,[%0],%1;" ::"r"(addr), "r"(bytes) : "memory")
// st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [dst], value, [bar]: 向另一 CTA 的共享内存异步写入 4 字节.
// 将 value 异步写入 dst, 写入完成后硬件将 bar 处远端屏障的事务计数减 4.
// dst (%0, "r"):   目标 CTA 共享内存中接收数据的 32 位集群地址, 需 4 字节对齐.
// value (%1, "r"): 32 位输入, 当前 CTA 的 T0 从 in[blockIdx.x] 读出的无符号整数.
// bar (%2, "r"):   目标 CTA 共享内存中屏障的 32 位集群地址, 需 8 字节对齐.
#define ST_ASYNC_REMOTE(dst, value, bar) \
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0],%1,[%2];" ::"r"(dst), "r"(value), "r"(bar) : "memory")
// fence.mbarrier_init.release.cluster: 向集群发布屏障初始化结果.
// 配合集群同步, 让其他 CTA 看到当前线程对本 CTA 共享内存中屏障的初始化结果.
#define MBARRIER_INIT_RELEASE() asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
__global__ void __cluster_dims__(2, 1, 1) cluster_barrier_tx_kernel(const unsigned* in, int* out) {
    __shared__ __align__(8) unsigned long long mbarrier;
    __shared__ unsigned value;
    unsigned mbarrier_addr = static_cast<unsigned>(__cvta_generic_to_shared(&mbarrier));
    unsigned value_addr = static_cast<unsigned>(__cvta_generic_to_shared(&value));
    if (threadIdx.x == 0) {
        // CTA_0/CTA_1 的 T0 各自初始化本 CTA 的 mbarrier, phase=0, pending=1, tx_count=0.
        MBARRIER_INIT(mbarrier_addr, 1);
        // 配合后续的 cluster.sync(), 让其他 CTA 看到本 CTA 的 mbarrier 初始化结果.
        MBARRIER_INIT_RELEASE();
        // 让 async proxy 看到线程 0 通过 generic proxy 完成的 mbarrier 初始化结果.
        FENCE_PROXY_ASYNC_SHARED();
    }
    // CTA_0/CTA_1 的 32 个线程等 T0 初始化并发布 mbarrier.
    __syncthreads();
    auto cluster = cooperative_groups::this_cluster();
    // 两个 CTA 的所有线程都到达后, 各自的 T0 才能访问对方已初始化的 mbarrier.
    cluster.sync();
    if (threadIdx.x == 0) {
        unsigned another_rank_mbarrier_addr, another_rank_value_addr, done;
        // CTA_0 的 T0 选 rank 1, CTA_1 的 T0 选 rank 0, 分别取得对方 mbarrier 和 value 的集群地址.
        MAPA_SHARED(another_rank_mbarrier_addr, mbarrier_addr, 1 - blockIdx.x);
        MAPA_SHARED(another_rank_value_addr, value_addr, 1 - blockIdx.x);
        // 同时修改另一个CTA another_rank_mbarrier_addr 的 mbarrier 中的两个计数器
        // pending--, tx_count += 4
        MBARRIER_REMOTE_EXPECT(another_rank_mbarrier_addr, 4);
        // 当前 CTA 向另一个 CTA 的 shared memory 异步写入 4 字节
        // CTA_0 的 T0 将 in[0] = 17 写入 CTA_1 的 value, CTA_1 的 T0 将 in[1] = 18 写入 CTA_0 的 value.
        ST_ASYNC_REMOTE(another_rank_value_addr, in[blockIdx.x], another_rank_mbarrier_addr);
        // 每个 T0 等待本 CTA 的 mbarrier. 对方写入完成后, 硬件将本 CTA 的 tx_count 减 4.
        // 第 0 轮的 pending 和 tx_count 都归零后, 该轮完成, T0 才能读取 value.
        do {
            MBARRIER_WAIT(done, mbarrier_addr, 0);
        } while (!done);
        // CTA_0 读到 18, CTA_1 读到 17, 分别写入 out[0] 和 out[1].
        out[blockIdx.x] = value;
    }
    // 两个 CTA 都读完收到的值后再退出, 防止任一 CTA 提前退出导致其共享内存失效.
    cluster.sync();
}
int main() {
    int *p = nullptr, host[2]{};
    unsigned host_in[2];
    for (int i = 0; i < 2; ++i) host_in[i] = 17 + i;
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    cluster_barrier_tx_kernel<<<2, 32>>>(device_in, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    const int ref[] = {18, 17};
    verify::equal(host, ref);
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_in));
}
