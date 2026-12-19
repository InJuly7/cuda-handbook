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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
__global__ void tcgen05_copy_kernel(unsigned* out) {
    __shared__ __align__(128) unsigned shared[128 * 8];
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ unsigned base;
    unsigned t = threadIdx.x;
    for (int i = t; i < 128 * 8; i += 128) shared[i] = 0x12345678u;
    if (t < 32) {
        unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(&base));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" ::"r"(a) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    if (t == 0) asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(bar) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (t == 0) {
        unsigned long long address = __cvta_generic_to_shared(shared);
        unsigned long long desc = (address >> 4) | (8ull << 16) | (16ull << 32) | (1ull << 46);
        asm volatile("tcgen05.cp.cta_group::1.128x256b [%0], %1;" ::"r"(base), "l"(desc) : "memory");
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
        out[t * 8 + col] = bits;
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (t < 32) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" ::"r"(base) : "memory");
}
int main() {
    unsigned *p = nullptr, host[128 * 8]{};
    check(cudaMalloc(&p, sizeof(host)));
    tcgen05_copy_kernel<<<1, 128>>>(p);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0x12345678u);
    check(cudaFree(p));
}
