/* demo-meta
{
  "id": "sm90.combination.async.mbarrier_ring",
  "title": "Two-stage barrier ring with phase reuse",
  "stage": "sm90",
  "kind": "combination",
  "topic": "async",
  "target": "sm_90",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each slot has an independent transaction barrier; reusing a stage toggles the phase only after its previous payload has been consumed."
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
// global proxy fence 将普通 global 写发布给 bulk copy 的 async proxy.
#define FENCE_PROXY_ASYNC_GLOBAL() asm volatile("fence.proxy.async.global;" ::: "memory")
// cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes 拷贝 128 字节, 完成时递减 barrier 的事务计数.
// "r" 传入 shared 32 位目的地址/barrier 地址, "l" 传入 global 64 位源地址; 拷贝地址要求 16 字节对齐.
#define BULK_G2S(dst, src, bar) \
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],128,[%2];" ::"r"(dst), "l"(src), "r"(bar) : "memory")
__global__ void mbarrier_ring_kernel(const int* in, int* out) {
    __shared__ __align__(16) int slots[2][32];
    __shared__ __align__(8) unsigned long long bars[2];
    int lane = threadIdx.x;
    for (int tile = 0; tile < 4; ++tile) out[128 + tile * 32 + lane] = in[tile * 32 + lane];
    // 源数据位于 out[128..255], 分为 4 个 32-int tile: [0..31], [100..131], [200..231], [300..331].
    // 各 lane 将自己的 global 写通过 proxy fence 发布给 bulk copy, 再用 warp 同步等齐全部写入.
    FENCE_PROXY_ASYNC_GLOBAL();
    __syncwarp();
    if (lane < 2) {
        // T0,T1 分别初始化两个独立的 mbarrier, 每个 phase 只需 T0 arrive 一次, tx-count 初始为 0.
        MBARRIER_INIT(static_cast<unsigned>(__cvta_generic_to_shared(&bars[lane])), 1);
        FENCE_PROXY_ASYNC_SHARED();
    }
    __syncwarp();
    for (int tile = 0; tile < 4; ++tile) {
        // tile:       0       1       2       3
        // slot:       0       1       0       1
        // wait phase: 0       0       1       1
        // barrier:    bars0   bars1   bars0   bars1
        // 每个槽独立推进 phase; phase=tile/2 在本例只取 0,1, 若继续循环应使用 phase%2 作为 parity.
        int slot = tile % 2, phase = tile / 2;
        unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(&bars[slot]));
        if (lane == 0) {
            // T0 为当前槽登记一次 arrival 和 128 B 事务, 使 (arrival,tx) 从 (1,0) 变成 (0,128).
            // bulk 写完对应 slots[slot] 后 tx 归零并推进这个槽的 phase, 其他槽的 barrier 不受影响.
            MBARRIER_EXPECT(a, 128);
            BULK_G2S(static_cast<unsigned>(__cvta_generic_to_shared(slots[slot])), out + 128 + tile * 32, a);
        }
        unsigned done;
        do {
            MBARRIER_WAIT(done, a, phase);
        } while (!done);
        // 所有 lane wait 成功后读取相邻元素, tile0 的输出为 [1,0,3,2,...], tile1 以 [101,100,...] 开始.
        out[tile * 32 + lane] = slots[slot][lane ^ 1];
        // 等待全部 lane 读完当前槽; 之后才允许 T0 继续下一轮, 避免下一次复用槽时覆盖仍在读取的数据.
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
