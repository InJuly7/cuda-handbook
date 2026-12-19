/* demo-meta
{
  "id": "sm90.ptx.matrix.wgmma_ss",
  "title": "WGMMA shared/shared",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_90a",
  "learned": false,
  "primitives": [
    "wgmma.mma_async.ss",
    "wgmma.fence",
    "wgmma.commit_group",
    "wgmma.wait_group"
  ],
  "variants": [
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16",
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16",
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16",
    "wgmma.fence.sync.aligned",
    "wgmma.commit_group.sync.aligned",
    "wgmma.wait_group.sync.aligned"
  ],
  "knowledge_points": [
    "All 128 warpgroup lanes participate; all accumulator values match 16*1*2+1.",
    "Fence, group commit and wait establish the async register lifetime."
  ],
  "prerequisites": [
    "sm80.ptx.matrix.mma_sync_f32",
    "sm90.ptx.async.bulk_store"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ],
  "warp_reason": "WGMMA requires one 128-thread warpgroup."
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

#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define WGMMA_FENCE_ACCUMULATORS(C0, C1, C2, C3) asm volatile("" : "+f"(C0), "+f"(C1), "+f"(C2), "+f"(C3))
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
#define WGMMA_M64N8K16_F32_SS(C0, C1, C2, C3, desc_a, desc_b) \
    asm volatile(                                             \
        "{ .reg .pred p; setp.ne.u32 p, 1, 0;"                \
        " wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16"  \
        " {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0; }"            \
        : "+f"(C0), "+f"(C1), "+f"(C2), "+f"(C3)              \
        : "l"(desc_a), "l"(desc_b)                            \
        : "memory")
#define WGMMA_COMMIT_GROUP() asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory")
#define WGMMA_WAIT_GROUP(n) asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(n) : "memory")

__device__ unsigned long long descriptor(const void* p) {
    unsigned long long address = __cvta_generic_to_shared(p);
    return (address >> 4) | (8ull << 16) | (16ull << 32);
}
__global__ void wgmma_ss_kernel(int* out) {
    __shared__ __align__(128) __half sa[64 * 16], sb[8 * 16];
    for (int i = threadIdx.x; i < 64 * 16; i += 128) sa[i] = __float2half(1);
    for (int i = threadIdx.x; i < 8 * 16; i += 128) sb[i] = __float2half(2);
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    float c0 = 1, c1 = 1, c2 = 1, c3 = 1;
    unsigned long long db = descriptor(sb);
    WGMMA_FENCE_ACCUMULATORS(c0, c1, c2, c3);
    WGMMA_FENCE();

    unsigned long long da = descriptor(sa);
    WGMMA_M64N8K16_F32_SS(c0, c1, c2, c3, da, db);

    WGMMA_COMMIT_GROUP();
    WGMMA_WAIT_GROUP(0);
    WGMMA_FENCE_ACCUMULATORS(c0, c1, c2, c3);
    out[threadIdx.x] = c0 == 33 && c1 == 33 && c2 == 33 && c3 == 33;
}
int main() {
    int *device = nullptr, host[128]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    wgmma_ss_kernel<<<1, 128>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
