/* demo-meta
{
  "id": "sm90.ptx.synchronization.cluster_barrier_remote",
  "title": "Remote cluster mbarrier arrival",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_90",
  "learned": false,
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// mbarrier.init.shared.b64 初始化一个 8 字节对齐的 shared barrier, 设置每 phase 的 arrival count.
// "r" 为 32 位 shared 地址, 本例 count 固定为 1.
#define MBARRIER_INIT(addr) asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(addr) : "memory")
// fence.mbarrier_init.release.cluster 将本线程的 mbarrier 初始化发布到 cluster 范围.
// 配合随后 cluster barrier 的 arrive/wait, 其他 CTA 才能安全访问这个远端 mbarrier.
#define MBARRIER_INIT_RELEASE() asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
// mapa.shared::cluster.u32 dst,src,rank 保留 src 的 shared 偏移, 将地址映射到同一 cluster 内 rank 指定的 CTA.
// 三个操作数都是 32 位寄存器 ("=r" 输出, "r" 输入).
#define MAPA_SHARED(dst, src, rank) asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(dst) : "r"(src), "r"(rank))
// mbarrier.arrive.shared::cluster.b64 _,[addr] 在目标 CTA 的屏障执行一次 arrive, 令它的剩余到达次数减 1.
// 访问 remote mbarrier 时目的 state token 必须使用 _, 此处仅需要发送到达信号.
#define MBARRIER_REMOTE_ARRIVE(addr) asm volatile("mbarrier.arrive.shared::cluster.b64 _,[%0];" ::"r"(addr) : "memory")
// mbarrier.try_wait.parity 检查给定 parity 的 phase 完成状态, 可短暂挂起调用线程; selp 将谓词转换为 0/1.
// "=r" 为 32 位结果, "r" 为 shared 地址, 此处 phase 固定为 0.
#define MBARRIER_WAIT(done, addr) \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],0;selp.u32 %0,1,0,p; }" : "=r"(done) : "r"(addr) : "memory")
// cluster.arrive 通知当前线程已到达 cluster barrier, .relaxed 依赖此前的 mbarrier_init release fence 发布初始化.
// cluster.wait 等待 cluster 全部参与线程到达, .aligned 要求 CTA 的全部线程一致执行.
#define CLUSTER_ARRIVE_RELAXED() asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory")
#define CLUSTER_WAIT() asm volatile("barrier.cluster.wait.aligned;" ::: "memory")
__global__ void __cluster_dims__(2, 1, 1) cluster_barrier_remote_kernel(int* out) {
    __shared__ __align__(8) unsigned long long b;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&b));
    if (threadIdx.x == 0) {
        // 两个 CTA 各自初始化本地 b, pending arrival=1, phase=0, 再执行 cluster 范围初始化发布.
        MBARRIER_INIT(addr);
        MBARRIER_INIT_RELEASE();
    }
    __syncthreads();
    // 本地同步保证所有线程先等待 T0 初始化, cluster arrive/wait 保证两个 CTA 的 b 均已就绪.
    CLUSTER_ARRIVE_RELAXED();
    CLUSTER_WAIT();
    if (threadIdx.x == 0) {
        unsigned remote, done;
        // CTA0 T0: mapa(rank1,b) -> arrive b1 -> wait 本地 b0 的 phase0.
        // CTA1 T0: mapa(rank0,b) -> arrive b0 -> wait 本地 b1 的 phase0.
        // 每个本地 b 的计数 1->0 是由对方 CTA 的 T0 触发, wait 成功即证明已收到对方的信号.
        MAPA_SHARED(remote, addr, 1 - blockIdx.x);
        MBARRIER_REMOTE_ARRIVE(remote);
        do {
            MBARRIER_WAIT(done, addr);
        } while (!done);
        out[blockIdx.x] = done;
    }
    __syncthreads();
    // 保持两个 CTA 的 shared memory 有效, 直到所有远端 arrive 和本地 wait 完成后才退出.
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
