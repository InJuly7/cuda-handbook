/* demo-meta
{
  "id": "sm90.ptx.async.bulk_load",
  "title": "Bulk global to shared copy",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "cp.async.bulk.shared::cta.global",
    "mbarrier.arrive.expect_tx",
    "fence.proxy.async.shared::cta"
  ],
  "variants": [
    "mbarrier.arrive.expect_tx.shared::cta.b64"
  ],
  "knowledge_points": [
    "One thread initiates a bulk copy; the transaction barrier completes only after expected bytes arrive."
  ],
  "prerequisites": [
    "sm90.ptx.synchronization.mbarrier_parity",
    "sm80.ptx.async.cp_async"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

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
// fence.proxy.async.shared::cta 建立 CTA shared 的 generic/async proxy 访问顺序, memory clobber 约束编译器重排.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// mbarrier.try_wait.parity 检查给定 parity 的 phase 完成状态, 可短暂挂起调用线程; selp 将谓词转换为 0/1.
// "=r" 为 32 位结果, "r" 为 shared 地址, 此处 phase 固定为 0.
#define MBARRIER_TRY_WAIT_PARITY(done, addr)                              \
    asm volatile(                                                         \
        "{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0;" \
        " selp.u32 %0, 1, 0, p; }"                                        \
        : "=r"(done)                                                      \
        : "r"(addr)                                                       \
        : "memory")
// mbarrier.arrive.expect_tx 将 pending arrival 减 1, 同时将预期事务字节数加入 tx-count.
// phase 完成须 arrival count 和 tx-count 同时归零; _ 表示丢弃 state token.
#define MBARRIER_ARRIVE_EXPECT_TX(bar, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "n"(bytes) : "memory")
// cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [dst],[src],size,[bar]: 单线程提交整块拷贝.
// size 为 16 字节的整数倍且地址需 16 字节对齐, 完成后按 size 字节递减 mbarrier tx-count.
// "r" 为 32 位 shared 地址, "l" 为 64 位 global 地址, "n" 为立即数字节数.
#define CP_ASYNC_BULK_G2S(dst, src, bar, bytes)                                                                                                   \
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %3, [%2];" ::"r"(dst), "l"(src), "r"(bar), "n"(bytes) \
                 : "memory")

__device__ unsigned init_barrier(unsigned long long* barrier) {
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(barrier));
    MBARRIER_INIT(address, 1);
    FENCE_PROXY_ASYNC_SHARED();
    return address;
}
__device__ void wait_barrier(unsigned address) {
    unsigned done;
    do {
        MBARRIER_TRY_WAIT_PARITY(done, address);
    } while (!done);
}

__global__ void bulk_load_kernel(const int* input, int* output) {
    __shared__ __align__(16) int s[32];
    __shared__ __align__(8) unsigned long long barrier;
    if (threadIdx.x == 0) {
        unsigned addr = init_barrier(&barrier);
        unsigned dest = static_cast<unsigned>(__cvta_generic_to_shared(s));
        // 单个 T0 arrive 并登记 128 字节的事务, 等待 pending arrivals 和 tx-count 都为 0 后才能读取 s.
        MBARRIER_ARRIVE_EXPECT_TX(addr, 128);
        CP_ASYNC_BULK_G2S(dest, input, addr, 128);
        wait_barrier(addr);
    }
    __syncthreads();
    output[threadIdx.x] = s[threadIdx.x];
}

int main() {
    int source[32], result[32]{};
    for (int i = 0; i < 32; ++i) source[i] = i * 3 + 1;
    int *input = nullptr, *output = nullptr;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));

    bulk_load_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, source);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
