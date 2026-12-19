/* demo-meta
{
  "id": "blackwell.ptx.matrix.tcgen05_mma",
  "title": "SM100 Tensor Core MMA",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_100a",
  "learned": false,
  "primitives": [
    "tcgen05.mma",
    "tcgen05.commit",
    "tcgen05.fence::after_thread_sync"
  ],
  "variants": [
    "tcgen05.mma.cta_group::1.kind::f16",
    "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64",
    "tcgen05.fence::before_thread_sync"
  ],
  "knowledge_points": [
    "A single thread issues FP16 128x8x16 MMA into tensor memory; mbarrier completion precedes four-warp tensor-memory loads."
  ],
  "prerequisites": [
    "blackwell.ptx.tensor_memory.tmem_store_load",
    "sm90.ptx.matrix.wgmma_ss",
    "sm90.ptx.synchronization.mbarrier_parity"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ],
  "warp_reason": "Four warps cover all 128 tensor-memory rows."
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#include <cuda_fp16.h>
__device__ unsigned long long descriptor(const void* ptr) {
    unsigned long long a = __cvta_generic_to_shared(ptr);
    return (a >> 4) | (8ull << 16) | (16ull << 32) | (1ull << 46);
}
__global__ void tcgen05_mma_kernel(float* out) {
    __shared__ __align__(128) __half a[128 * 16], b[8 * 16];
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ unsigned base;
    unsigned t = threadIdx.x;
    for (int i = t; i < 128 * 16; i += 128) a[i] = __float2half(1);
    for (int i = t; i < 8 * 16; i += 128) b[i] = __float2half(2);
    if (t < 32) {
        unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(&base));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" ::"r"(address) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    if (t == 0) asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(bar) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (t == 0) {
        unsigned desc = (8u << 24) | (1u << 17) | (1u << 4);
        auto da = descriptor(a), db = descriptor(b);
        asm volatile(
            "{ .reg .pred p; setp.ne.u32 p, %4, 0;"
            " tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%4,%4,%4,%4}, p; }" ::"r"(base),
            "l"(da),
            "l"(db),
            "r"(desc),
            "r"(0u)
            : "memory");
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(bar) : "memory");
        unsigned done;
        do {
            asm volatile(
                "{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0;"
                " selp.u32 %0, 1, 0, p; }"
                : "=r"(done)
                : "r"(bar)
                : "memory");
        } while (!done);
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    for (unsigned col = 0; col < 8; ++col) {
        unsigned addr = base + ((t / 32) * 32u << 16) + col, bits;
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(bits) : "r"(addr) : "memory");
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        out[t * 8 + col] = __uint_as_float(bits);
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (t < 32) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" ::"r"(base) : "memory");
}
int main() {
    float *p = nullptr, host[128 * 8]{};
    check(cudaMalloc(&p, sizeof(host)));
    tcgen05_mma_kernel<<<1, 128>>>(p);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 32);
    check(cudaFree(p));
}
