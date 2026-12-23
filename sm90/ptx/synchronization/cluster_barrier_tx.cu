/* demo-meta
{
  "id": "sm90.ptx.synchronization.cluster_barrier_tx",
  "title": "Remote cluster mbarrier transaction",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_90",
  "learned": false,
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// mbarrier.init.shared.b64 初始化一个 8 字节对齐的 shared barrier, 设置每 phase 的 arrival count.
// "r" 为 32 位 shared 地址, "n" 为立即数 count.
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
// mbarrier.arrive.expect_tx 将 pending arrival 减 1, 同时将预期事务字节数加入 tx-count.
// phase 完成须 arrival count 和 tx-count 同时归零; _ 表示丢弃 state token.
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes) : "memory")
// mbarrier.try_wait.parity 检查给定 parity 的 phase 完成状态, 可短暂挂起调用线程; selp 将谓词转换为 0/1.
// "=r" 为 32 位结果, "r" 为 shared 地址及 phase parity.
#define MBARRIER_WAIT(done, addr, phase)                                                               \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" \
                 : "=r"(done)                                                                          \
                 : "r"(addr), "r"(phase)                                                               \
                 : "memory")
// fence.proxy.async.shared::cta 建立 CTA shared 的 generic/async proxy 访问顺序, memory clobber 约束编译器重排.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// mapa.shared::cluster.u32 dst,src,rank: 将本地 shared 偏移映射到目标 CTA 的对应 shared 地址, 三个操作数都是 32 位寄存器.
#define MAPA_SHARED(dst, src, rank) asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(dst) : "r"(src), "r"(rank))
// mbarrier.arrive.expect_tx.shared::cluster.b64 _,[addr],bytes 对 remote barrier arrive 并增加预期事务字节数.
// addr 和 bytes 都用 32 位 "r" 寄存器.
#define MBARRIER_REMOTE_EXPECT(addr, bytes) \
    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _,[%0],%1;" ::"r"(addr), "r"(bytes) : "memory")
// st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [dst],value,[bar]: 异步写入远端 shared 的 4 B 无符号整数.
// dst 和 bar 都指向目标 CTA, 数据写完时自动将其 mbarrier 的 tx-count 减少 4 B.
// %0=远端目的地址, %1=value, %2=远端 mbarrier 地址, 三个输入均为 32 位 "r" 寄存器.
#define ST_ASYNC_REMOTE(dst, value, bar) \
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0],%1,[%2];" ::"r"(dst), "r"(value), "r"(bar) : "memory")
// 发布本地 mbarrier 初始化, 与后续 cluster 同步配合使远端 CTA 可以操作该对象.
#define MBARRIER_INIT_RELEASE() asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
__global__ void __cluster_dims__(2, 1, 1) cluster_barrier_tx_kernel(const unsigned* in, int* out) {
    __shared__ __align__(8) unsigned long long b;
    __shared__ unsigned value;
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(&b)), v = static_cast<unsigned>(__cvta_generic_to_shared(&value));
    if (threadIdx.x == 0) {
        // 每个 CTA 只有 T0 初始化自己的 b: phase0, pending arrival=1, tx-count=0.
        MBARRIER_INIT(a, 1);
        MBARRIER_INIT_RELEASE();
        FENCE_PROXY_ASYNC_SHARED();
    }
    __syncthreads();
    auto cluster = cooperative_groups::this_cluster();
    // 保证两个 CTA 的 b 均已初始化, 远端 arrive.expect_tx 和 st.async 才能使用它们.
    cluster.sync();
    if (threadIdx.x == 0) {
        unsigned rb, rv, done;
        MAPA_SHARED(rb, a, 1 - blockIdx.x);
        MAPA_SHARED(rv, v, 1 - blockIdx.x);
        // rb 指向对方的 b, rv 指向对方的 value. 两个 CTA 互相发送:
        // CTA0 -> rb1 预期 4 B -> rv1 写 17 -> 完成 b1 的事务
        // CTA1 -> rb0 预期 4 B -> rv0 写 18 -> 完成 b0 的事务
        // 对接收方的本地 b, (arrival,tx)=(1,0) -> (0,4) -> (0,0), phase0 自动完成.
        // remote expect 只表示数据即将写入, 本地 try_wait 成功才保证 4 B 写入完成并可读取.
        MBARRIER_REMOTE_EXPECT(rb, 4);
        ST_ASYNC_REMOTE(rv, in[blockIdx.x], rb);
        do {
            MBARRIER_WAIT(done, a, 0);
        } while (!done);
        out[blockIdx.x] = value;
    }
    // CTA0 读到 18, CTA1 读到 17, 退出前确保远端操作都已结束.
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
