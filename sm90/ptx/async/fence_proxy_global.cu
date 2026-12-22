/* demo-meta
{
  "id": "sm90.ptx.async.fence_proxy_global",
  "title": "Async proxy fence for global data",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_90",
  "learned": false,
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
// fence.proxy.async.global 在 global 地址空间建立 generic proxy 与 async proxy 的排序, memory clobber 约束编译器重排.
#define FENCE_PROXY_ASYNC_GLOBAL() asm volatile("fence.proxy.async.global;" ::: "memory")
// cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes 拷贝 128 字节, 完成时递减 barrier 的事务计数.
// "r" 传入 shared 32 位目的地址/barrier 地址, "l" 传入 global 64 位源地址; 拷贝地址要求 16 字节对齐.
#define BULK_G2S(dst, src, bar) \
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],128,[%2];" ::"r"(dst), "l"(src), "r"(bar) : "memory")
__global__ void fence_proxy_global_kernel(int* out) {
    __shared__ __align__(16) int tile[32];
    __shared__ __align__(8) unsigned long long b;
    int i = threadIdx.x;
    out[32 + i] = 4 * i + 3;
    // 所有 lane 先将自己的 global 写发布给 async proxy, 再同步 warp; T0 的 bulk copy 才能正确读取这 128 字节.
    FENCE_PROXY_ASYNC_GLOBAL();
    __syncwarp();
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(&b));
    if (i == 0) {
        MBARRIER_INIT(a, 1);
        FENCE_PROXY_ASYNC_SHARED();
        MBARRIER_EXPECT(a, 128);
        BULK_G2S(static_cast<unsigned>(__cvta_generic_to_shared(tile)), out + 32, a);
        unsigned done;
        do {
            MBARRIER_WAIT(done, a, 0);
        } while (!done);
    }
    __syncwarp();
    out[i] = tile[i ^ 1];
}
int main() {
    int host[64]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fence_proxy_global_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return host[i] == 4 * (i ^ 1) + 3; });

    CUDA_CHECK(cudaFree(device));
}
