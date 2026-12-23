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
// 普通 arrive 只减少 pending arrival, 用于 consumer 完成读取后发出 free 信号, 不登记额外事务字节.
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
    // 一个 block 有 5 个 warp (160 线程). producer 是 warp4 (T128..T159), consumer 是 warp0..3 (T0..T127).
    // 使用两个 shared slot, 每个 slot 32 个 int, 各有独立的两个 mbarrier:
    // ready[slot]: producer 登记事务, bulk copy 完成后推进 phase, consumer 等它才能读取数据.
    // free[slot]:  consumer 读完后 arrive, producer 等它才能重新覆盖这个槽.
    __shared__ __align__(8) unsigned long long ready[2], free[2];
    int t = threadIdx.x;
    if (t < 2) {
        MBARRIER_INIT(static_cast<unsigned>(__cvta_generic_to_shared(&ready[t])));
        MBARRIER_INIT(static_cast<unsigned>(__cvta_generic_to_shared(&free[t])));
        FENCE_PROXY_ASYNC_SHARED();
    }
    __syncthreads();
    // 四个 tile 对应 input[0..31], [32..63], [64..95], [96..127], 每个 128 B.
    // tile:                 0       1       2       3
    // slot:                 0       1       0       1
    // ready wait phase:     0       0       1       1
    // producer free wait:   无      无      free0/0 free1/0
    // T128 是唯一 producer 提交者, 可以先提交 tile0 和 tile1 到两个空闲槽, 允许与 consumer 重叠执行.
    if (t == 128) {
        for (int tile = 0; tile < 4; ++tile) {
            int slot = tile % 2, phase = tile / 2;
            unsigned r = static_cast<unsigned>(__cvta_generic_to_shared(&ready[slot])),
                     f = static_cast<unsigned>(__cvta_generic_to_shared(&free[slot]));
            // 例如 tile2 要复用 slot0, 必须先等待 tile0 的 consumer 通过 free[0] 完成 phase0.
            if (tile >= 2) pipeline_wait(f, phase - 1);
            MBARRIER_EXPECT(r, 128);
            // ready 的 (arrival,tx)=(1,0)->(0,128), bulk 写完后 (0,0), 自动推进该槽对应轮次.
            BULK_G2S(static_cast<unsigned>(__cvta_generic_to_shared(slots[slot])), input + 32 * tile, r);
        }
    }
    // consumer 先等待该槽当前 ready phase 完成, 所有 128 个线程参加协议, T0..T31 读取并计算.
    if (t < 128) {
        for (int tile = 0; tile < 4; ++tile) {
            int slot = tile % 2, phase = tile / 2;
            unsigned r = static_cast<unsigned>(__cvta_generic_to_shared(&ready[slot]));
            pipeline_wait(r, phase);
            // 例 tile0: slots[0]=[1,2,...,32], 相邻 lane 交换后乘 2, 输出 [4,2,8,6,...,64,62].
            if (t < 32) out[32 * tile + t] = 2 * slots[slot][t ^ 1];
            // CONSUMER_SYNC() 只等待 128 个消费者 (不含 producer), 保证读取操作全部结束.
            // 随后 T0 对 free[slot] arrive, pending 从 1 变为 0, producer 的对应 wait 才可能成功.
            // 单槽协议循环: producer 写 -> ready 完成 -> consumer 读 -> free 完成 -> producer 可再次写.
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
