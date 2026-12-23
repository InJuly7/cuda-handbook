/* demo-meta
{
  "id": "blackwell.ptx.matrix.tcgen05_mma_2cta",
  "title": "CTA-pair TCGEN05 MMA",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_100a",
  "learned": false,
  "primitives": [
    "tcgen05.alloc.cta_group::2",
    "tcgen05.mma.cta_group::2",
    "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster",
    "tcgen05.dealloc.cta_group::2"
  ],
  "variants": [],
  "knowledge_points": [
    "Two CTA warps allocate TMEM collectively; the pair leader issues a dense matrix multiply and multicasts completion to both CTA barriers."
  ],
  "prerequisites": [
    "blackwell.ptx.matrix.tcgen05_mma",
    "sm90.ptx.synchronization.cluster_barrier_remote"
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
#include <cuda_fp16.h>
#include <cooperative_groups.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define MBARRIER_INIT(addr) asm volatile("mbarrier.init.shared.b64 [%0],1;" ::"r"(addr) : "memory")
#define MBARRIER_INIT_RELEASE() asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
#define MBARRIER_EXPECT(addr, bytes) \
    asm volatile("mbarrier.arrive.expect_tx.cluster.relaxed.shared::cta.b64 _,[%0],%1;" ::"r"(addr), "r"(bytes) : "memory")
#define MBARRIER_WAIT(done, addr, phase)                                                                                  \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%1],%2;selp.u32 %0,1,0,p;}" \
                 : "=r"(done)                                                                                             \
                 : "r"(addr), "r"(phase)                                                                                  \
                 : "memory")
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define TCGEN05_ALLOC(addr) asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0],32;" ::"r"(addr) : "memory")
#define TCGEN05_RELINQUISH() asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory")
#define TCGEN05_DEALLOC(addr) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,32;" ::"r"(addr) : "memory")
#define TCGEN05_MMA(tmem, da, db, idesc, zero)                                                                                                    \
    asm volatile("{.reg .pred p; setp.ne.u32 p,%4,0; tcgen05.mma.cta_group::2.kind::f16 [%0],%1,%2,%3,{%4,%4,%4,%4,%4,%4,%4,%4},p;}" ::"r"(tmem), \
                 "l"(da),                                                                                                                         \
                 "l"(db),                                                                                                                         \
                 "r"(idesc),                                                                                                                      \
                 "r"(zero)                                                                                                                        \
                 : "memory")
#define TCGEN05_COMMIT(bar, mask)                                                                                                          \
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0],%1;" ::"r"(bar), "h"(mask) \
                 : "memor"                                                                                                                 \
                   "y")
#define TCGEN05_FENCE_AFTER() asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory")
#define TCGEN05_FENCE_BEFORE() asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory")
#define TCGEN05_LD(bits, addr) asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];" : "=r"(bits) : "r"(addr) : "memory")
#define TCGEN05_WAIT_LD() asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory")
__device__ unsigned long long descriptor(const void* p) { return (__cvta_generic_to_shared(p) >> 4) | (8ull << 16) | (16ull << 32) | (1ull << 46); }
__global__ void __cluster_dims__(2, 1, 1) tcgen05_mma_2cta_kernel(const __half* input_A, const __half* input_B, int* out) {
    __shared__ __align__(128) __half a[128 * 16], b[16 * 16];
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ unsigned base;
    auto cluster = cooperative_groups::this_cluster();
    int t = threadIdx.x;
    unsigned rank = cluster.block_rank();
    for (int i = t; i < 128 * 16; i += 128) a[i] = input_A[i];
    for (int i = t; i < 16 * 16; i += 128) b[i] = input_B[i];
    unsigned baraddr = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    if (t == 0) {
        MBARRIER_INIT(baraddr);
        MBARRIER_INIT_RELEASE();
    }
    FENCE_PROXY_ASYNC_SHARED();
    if (t < 32) {
        TCGEN05_ALLOC(static_cast<unsigned>(__cvta_generic_to_shared(&base)));
        TCGEN05_RELINQUISH();
    }
    cluster.sync();
    if (rank == 0 && t == 0) {
        unsigned idesc = (16u << 24) | (2u << 17) | (1u << 4);
        auto da = descriptor(a), db = descriptor(b);
        TCGEN05_MMA(base, da, db, idesc, 0u);
        TCGEN05_COMMIT(baraddr, static_cast<unsigned short>(3));
    }
    unsigned done;
    do {
        MBARRIER_WAIT(done, baraddr, 0);
    } while (!done);
    TCGEN05_FENCE_AFTER();
    unsigned bits;
    TCGEN05_LD(bits, base + ((t / 32) * 32u << 16));
    TCGEN05_WAIT_LD();
    out[rank * 128 + t] = __uint_as_float(bits) == 32;
    TCGEN05_FENCE_BEFORE();
    cluster.sync();
    if (t < 32) TCGEN05_DEALLOC(base);
}
int main() {
    int *p = nullptr, host[256]{};
    __half host_A[128 * 16];
    for (int i = 0; i < 128 * 16; ++i) host_A[i] = __float2half(1.f);
    __half* device_A = nullptr;
    CUDA_CHECK(cudaMalloc(&device_A, sizeof(host_A)));
    CUDA_CHECK(cudaMemcpy(device_A, host_A, sizeof(host_A), cudaMemcpyHostToDevice));
    __half host_B[16 * 16];
    for (int i = 0; i < 16 * 16; ++i) host_B[i] = __float2half(2.f);
    __half* device_B = nullptr;
    CUDA_CHECK(cudaMalloc(&device_B, sizeof(host_B)));
    CUDA_CHECK(cudaMemcpy(device_B, host_B, sizeof(host_B), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    tcgen05_mma_2cta_kernel<<<2, 128>>>(device_A, device_B, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_A));
    CUDA_CHECK(cudaFree(device_B));
}
