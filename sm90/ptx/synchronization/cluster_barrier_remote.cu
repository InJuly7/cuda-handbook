/* demo-meta
{
  "id": "sm90.ptx.synchronization.cluster_barrier_remote",
  "title": "Remote cluster mbarrier arrival",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_90",
  "learned": true,
  "primitives": [
    "mapa.shared::cluster",
    "mbarrier.arrive.shared::cluster",
    "fence.mbarrier_init.release.cluster",
    "barrier.cluster.arrive.relaxed",
    "barrier.cluster.wait"
  ],
  "variants": [],
  "knowledge_points": [
    "Two CTAs map each other shared addresses and send a remote mbarrier arrival; each waits for its local phase to complete."
  ],
  "prerequisites": [
    "sm90.cuda.cluster.cluster_group",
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
#define MBARRIER_INIT(addr) asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(addr) : "memory")
// fence.mbarrier_init.release.cluster: 向集群发布屏障初始化结果.
#define MBARRIER_INIT_RELEASE() asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
// mapa.shared::cluster.u32 dst, src, rank: 映射到指定 CTA 的共享内存.
// 保留 src 在源 CTA 共享内存中的偏移, 按 rank 选中对应 CTA, 把可用于远端访问的地址写入 dst.
// dst (%0, "=r"): 32 位输出, 目标 CTA 的集群共享内存地址.
// src (%1, "r"):  32 位输入, 源 CTA 共享内存中待映射对象的地址.
// rank (%2, "r"): 32 位目标 CTA 编号, 用 1 - blockIdx.x 选中对方.
#define MAPA_SHARED(dst, src, rank) asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(dst) : "r"(src), "r"(rank))
// mbarrier.arrive.shared::cluster.b64 _, [addr]: 向另一 CTA 的屏障报告一次到达.
// 将 addr 处远端屏障的剩余到达次数减 1. 远端到达必须用 _ 丢弃状态令牌, 接收方等待自己的屏障完成.
// addr (%0, "r"): 目标 CTA 共享内存中屏障的 32 位集群地址, 需 8 字节对齐.
#define MBARRIER_REMOTE_ARRIVE(addr) asm volatile("mbarrier.arrive.shared::cluster.b64 _,[%0];" ::"r"(addr) : "memory")
// mbarrier.try_wait.parity.shared.b64 p, [addr], 0: 尝试等待目标轮次完成.
// 检查 addr 处第 0 轮是否完成, 指令可短暂挂起调用线程. selp.u32 将谓词 p 转为 done = p ? 1 : 0.
// done (%0, "=r"): 32 位输出, 0 表示该轮次尚未确认. 1 表示指定轮次已完成.
// addr (%1, "r"):  CTA 共享内存中屏障的 32 位地址, 需 8 字节对齐.
#define MBARRIER_WAIT(done, addr) \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],0;selp.u32 %0,1,0,p; }" : "=r"(done) : "r"(addr) : "memory")
// barrier.cluster.arrive.relaxed.aligned: 当前 CTA 的线程报到, 更新 cluster barrier pedding.
// cluster 内的所有 CTA 的每个线程都要报到. relaxed 只记录到达,
#define CLUSTER_ARRIVE_RELAXED() asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory")
// barrier.cluster.wait.aligned: 当前线程在这里等待 cluster 内部的 CTA 的所有线程都执行完 arrive.
// 最后一个线程报到后, 先到的线程就能通过 wait, 不再被阻塞.
#define CLUSTER_WAIT() asm volatile("barrier.cluster.wait.aligned;" ::: "memory")
__global__ void __cluster_dims__(2, 1, 1) cluster_barrier_remote_kernel(int* out) {
    __shared__ __align__(8) unsigned long long mbarrier;
    unsigned mbarrier_addr = static_cast<unsigned>(__cvta_generic_to_shared(&mbarrier));
    if (threadIdx.x == 0) {
        // 两个 CTA 各自初始化 mbarrier, pending arrival=1, phase=0,
        // 执行 cluster 范围初始化发布, cluster 对内部的 CTA 初始化 mbarrier 对象可见.
        MBARRIER_INIT(mbarrier_addr);
        MBARRIER_INIT_RELEASE();
    }
    // CTA_0/CTA_1 的 32 个线程等 T0 初始化并发布 mbarrier.
    __syncthreads();
    // CTA_0/CTA_1 线程到达, 更新 Cluster barrier,
    // 每个线程等待 Cluster 内部 CTA 所有线程到达, 这里保证了两个 CTA 内部 mbarrier 初始化完成
    CLUSTER_ARRIVE_RELAXED();
    CLUSTER_WAIT();
    if (threadIdx.x == 0) {
        unsigned another_rank_mbarrier_addr, done;
        // 返回 another_rank_mbarrier_addr
        MAPA_SHARED(another_rank_mbarrier_addr, mbarrier_addr, 1 - blockIdx.x);
        // CTA_0 T0: mapa(rank1,b) -> arrive cta0_mbarrier -> wait cta0_mbarrier 的第 0 轮.
        // CTA_1 T0: mapa(rank0,b) -> arrive cta1_mbarrier -> wait cta1_mbarrier 的第 0 轮.
        // 对方 CTA 的 T0 将 mbarrier 的剩余到达次数(pedding)从 1 减到 0,
        // wait 成功即证明已收到对方的信号.
        MBARRIER_REMOTE_ARRIVE(another_rank_mbarrier_addr);
        do {
            MBARRIER_WAIT(done, mbarrier_addr);
        } while (!done);
        // 两个 CTA 分别确认 mbarrier 的第 0 轮完成, 因此 out[0] 和 out[1] 最终都为 1.
        out[blockIdx.x] = done;
    }
    __syncthreads();
    // 集群级同步可以防止某个 CTA 提前退出, 导致它的共享内存失效, 而另一个 CTA 仍在访问这块内存.
    // 使两个 CTA 的共享内存一直有效, 直到双方都发完信号并确认各自的屏障完成.
    cooperative_groups::this_cluster().sync();
}
int main() {
    int *p = nullptr, host[2]{};
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    cluster_barrier_remote_kernel<<<2, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(p));
}
