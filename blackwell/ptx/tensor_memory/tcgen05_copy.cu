/* demo-meta
{
  "id": "blackwell.ptx.tensor_memory.tcgen05_copy",
  "title": "SM100 shared to tensor memory copy",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "tensor_memory",
  "target": "sm_100a",
  "learned": false,
  "primitives": [
    "tcgen05.cp"
  ],
  "variants": [
    "tcgen05.cp.cta_group::1.128x256b"
  ],
  "knowledge_points": [
    "A single thread copies 128 rows by 256 bits from shared memory into tensor memory; a transaction barrier precedes the warp loads."
  ],
  "prerequisites": [
    "blackwell.ptx.matrix.tcgen05_mma"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ],
  "warp_reason": "Four warps cover all 128 tensor-memory lanes."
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

#define TCGEN05_ALLOC(addr, cols) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(addr), "n"(cols) : "memory")
#define TCGEN05_RELINQUISH_ALLOC_PERMIT() asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory")
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define TCGEN05_CP_128X256B(tmem, desc) asm volatile("tcgen05.cp.cta_group::1.128x256b [%0], %1;" ::"r"(tmem), "l"(desc) : "memory")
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

__global__ void tcgen05_copy_kernel(const unsigned* in, unsigned* out) {
    __shared__ __align__(128) unsigned shared[128 * 8];
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ unsigned base;
    unsigned t = threadIdx.x;
    for (int i = t; i < 128 * 8; i += 128) shared[i] = in[i];
    if (t < 32) {
        unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(&base));
        TCGEN05_ALLOC(a, 32);
        TCGEN05_RELINQUISH_ALLOC_PERMIT();
    }
    unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    if (t == 0) MBARRIER_INIT(bar, 1);
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    if (t == 0) {
        unsigned long long address = __cvta_generic_to_shared(shared);
        unsigned long long desc = (address >> 4) | (8ull << 16) | (16ull << 32) | (1ull << 46);
        TCGEN05_CP_128X256B(base, desc);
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
        out[t * 8 + col] = bits;
    }
    TCGEN05_FENCE_BEFORE_THREAD_SYNC();
    __syncthreads();
    if (t < 32) TCGEN05_DEALLOC(base, 32);
}
int main() {
    unsigned *p = nullptr, host[128 * 8]{};
    unsigned host_in[128 * 8];
    for (int i = 0; i < 128 * 8; ++i) host_in[i] = 0x12345678u;
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    tcgen05_copy_kernel<<<1, 128>>>(device_in, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0x12345678u);
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_in));
}
