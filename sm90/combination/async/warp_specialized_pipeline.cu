/* demo-meta
{
  "id": "sm90.combination.async.warp_specialized_pipeline",
  "title": "Warp-specialized producer and consumer ring",
  "stage": "sm90",
  "kind": "combination",
  "topic": "async",
  "target": "sm_90",
  "learned": false,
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
#define MBARRIER_INIT(addr) asm volatile("mbarrier.init.shared.b64 [%0],1;" ::"r"(addr) : "memory")
// mbarrier.arrive.expect_tx 将 pending arrival 减 1, 同时将预期事务字节数加入 tx-count.
// phase 完成须 arrival count 和 tx-count 同时归零; _ 表示丢弃 state token.
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],%1;" ::"r"(addr), "r"(bytes) : "memory")
#define MBARRIER_ARRIVE(addr) asm volatile("mbarrier.arrive.shared.b64 _,[%0];" ::"r"(addr) : "memory")
// mbarrier.try_wait.parity 检查给定 parity 的 phase 完成状态, 可短暂挂起调用线程; selp 将谓词转换为 0/1.
// "=r" 为 32 位结果, "r" 为 shared 地址及 phase parity.
#define MBARRIER_WAIT(done, addr, phase) \
    asm volatile("{.reg .pred p;mbarrier.try_wait.parity.shared.b64 p,[%1],%2;selp.u32 %0,1,0,p;}" : "=r"(done) : "r"(addr), "r"(phase) : "memory")
// fence.proxy.async.shared::cta 建立 CTA shared 的 generic/async proxy 访问顺序, memory clobber 约束编译器重排.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes 拷贝 128 字节, 完成时递减 barrier 的事务计数.
// "r" 传入 shared 32 位目的地址/barrier 地址, "l" 传入 global 64 位源地址; 拷贝地址要求 16 字节对齐.
#define BULK_G2S(dst, src, bar) \
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],128,[%2];" ::"r"(dst), "l"(src), "r"(bar) : "memory")
// barrier.cta.sync 1,128 仅同步 128 个 consumer (四个 warp), producer 不参与此 named barrier.
#define CONSUMER_SYNC() asm volatile("barrier.cta.sync 1,128;" ::: "memory")
__device__ void pipeline_wait(unsigned addr, unsigned phase) {
    unsigned done;
    do {
        MBARRIER_WAIT(done, addr, phase);
    } while (!done);
}
__global__ void warp_specialized_pipeline_kernel(const int* input, int* out) {
    __shared__ __align__(16) int slots[2][32];
    // 每个 slot 配置两个 barrier: ready 通知数据拷贝结束, free 通知 consumer 全部读完可复用.
    __shared__ __align__(8) unsigned long long ready[2], free[2];
    int t = threadIdx.x;
    if (t < 2) {
        MBARRIER_INIT(static_cast<unsigned>(__cvta_generic_to_shared(&ready[t])));
        MBARRIER_INIT(static_cast<unsigned>(__cvta_generic_to_shared(&free[t])));
        FENCE_PROXY_ASYNC_SHARED();
    }
    __syncthreads();
    // producer warp 中仅 T128 发起 128 字节的 bulk copy, 前两个 tile 可直接提交到空闲的不同槽.
    if (t == 128) {
        for (int tile = 0; tile < 4; ++tile) {
            int slot = tile % 2, phase = tile / 2;
            unsigned r = static_cast<unsigned>(__cvta_generic_to_shared(&ready[slot])),
                     f = static_cast<unsigned>(__cvta_generic_to_shared(&free[slot]));
            // slot 复用前等待上一轮 consumer 的 free phase; ready phase 则随本次传输的完成推进.
            if (tile >= 2) pipeline_wait(f, phase - 1);
            MBARRIER_EXPECT(r, 128);
            BULK_G2S(static_cast<unsigned>(__cvta_generic_to_shared(slots[slot])), input + 32 * tile, r);
        }
    }
    // 四个 consumer warp 等待对应 ready phase, 本例只有前 32 个线程执行读/计算.
    if (t < 128) {
        for (int tile = 0; tile < 4; ++tile) {
            int slot = tile % 2, phase = tile / 2;
            unsigned r = static_cast<unsigned>(__cvta_generic_to_shared(&ready[slot]));
            pipeline_wait(r, phase);
            if (t < 32) out[32 * tile + t] = 2 * slots[slot][t ^ 1];
            // 所有 consumer 到达 named barrier 后, 仅 T0 arrive free; 确保 producer 不会覆盖正在被读的 slot.
            CONSUMER_SYNC();
            if (t == 0) MBARRIER_ARRIVE(static_cast<unsigned>(__cvta_generic_to_shared(&free[slot])));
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
    verify::generated(result, [](int i) { return 2 * ((i ^ 1) + 1); });
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(q));
}
