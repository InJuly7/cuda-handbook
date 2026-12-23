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
#include <cuda_fp16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define TCGEN05_ALLOC(addr, cols) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(addr), "n"(cols) : "memory")
#define TCGEN05_RELINQUISH_ALLOC_PERMIT() asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory")
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define TCGEN05_MMA_F16(tmem, desc_a, desc_b, idesc, zero)                                       \
    asm volatile(                                                                                \
        "{ .reg .pred p; setp.ne.u32 p, %4, 0;"                                                  \
        " tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%4,%4,%4,%4}, p; }" ::"r"(tmem), \
        "l"(desc_a),                                                                             \
        "l"(desc_b),                                                                             \
        "r"(idesc),                                                                              \
        "r"(zero)                                                                                \
        : "memory")
#define TCGEN05_COMMIT(bar) asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(bar) : "memory")
#define MBARRIER_TRY_WAIT_PARITY(done, addr)                              \
    asm volatile(                                                         \
        "{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0;" \
        " selp.u32 %0, 1, 0, p; }"                                        \
        : "=r"(done)                                                      \
        : "r"(addr)                                                       \
        : "memory")
#define TCGEN05_FENCE_AFTER_THREAD_SYNC() asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory")
#define TCGEN05_LD_32X32B_X1(R, addr) asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(R) : "r"(addr) : "memory")
#define TCGEN05_WAIT_LD() asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory")
#define TCGEN05_FENCE_BEFORE_THREAD_SYNC() asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory")
#define TCGEN05_DEALLOC(tmem, cols) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "n"(cols) : "memory")

__device__ unsigned long long descriptor(const void* ptr) {
    unsigned long long a = __cvta_generic_to_shared(ptr);
    return (a >> 4) | (8ull << 16) | (16ull << 32) | (1ull << 46);
}
__global__ void tcgen05_mma_kernel(const __half* input_A, const __half* input_B, float* out) {
    __shared__ __align__(128) __half a[128 * 16], b[8 * 16];
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ unsigned base;
    unsigned t = threadIdx.x;
    for (int i = t; i < 128 * 16; i += 128) a[i] = input_A[i];
    for (int i = t; i < 8 * 16; i += 128) b[i] = input_B[i];
    if (t < 32) {
        unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(&base));
        TCGEN05_ALLOC(address, 32);
        TCGEN05_RELINQUISH_ALLOC_PERMIT();
    }
    unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    if (t == 0) MBARRIER_INIT(bar, 1);
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    if (t == 0) {
        unsigned desc = (8u << 24) | (1u << 17) | (1u << 4);
        auto da = descriptor(a), db = descriptor(b);
        TCGEN05_MMA_F16(base, da, db, desc, 0u);
        TCGEN05_COMMIT(bar);
        unsigned done;
        do {
            MBARRIER_TRY_WAIT_PARITY(done, bar);
        } while (!done);
    }
    __syncthreads();
    TCGEN05_FENCE_AFTER_THREAD_SYNC();
    for (unsigned col = 0; col < 8; ++col) {
        unsigned addr = base + ((t / 32) * 32u << 16) + col, bits;
        TCGEN05_LD_32X32B_X1(bits, addr);
        TCGEN05_WAIT_LD();
        out[t * 8 + col] = __uint_as_float(bits);
    }
    TCGEN05_FENCE_BEFORE_THREAD_SYNC();
    __syncthreads();
    if (t < 32) TCGEN05_DEALLOC(base, 32);
}
int main() {
    float *p = nullptr, host[128 * 8]{};
    __half host_A[128 * 16];
    for (int i = 0; i < 128 * 16; ++i) host_A[i] = __float2half(1.f);
    __half* device_A = nullptr;
    CUDA_CHECK(cudaMalloc(&device_A, sizeof(host_A)));
    CUDA_CHECK(cudaMemcpy(device_A, host_A, sizeof(host_A), cudaMemcpyHostToDevice));
    __half host_B[8 * 16];
    for (int i = 0; i < 8 * 16; ++i) host_B[i] = __float2half(2.f);
    __half* device_B = nullptr;
    CUDA_CHECK(cudaMalloc(&device_B, sizeof(host_B)));
    CUDA_CHECK(cudaMemcpy(device_B, host_B, sizeof(host_B), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    tcgen05_mma_kernel<<<1, 128>>>(device_A, device_B, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 32);
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_A));
    CUDA_CHECK(cudaFree(device_B));
}
