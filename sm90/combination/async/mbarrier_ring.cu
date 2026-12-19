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

#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes) : "memory")
#define MBARRIER_WAIT(done, addr, phase)                                                               \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" \
                 : "=r"(done)                                                                          \
                 : "r"(addr), "r"(phase)                                                               \
                 : "memory")
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define FENCE_PROXY_ASYNC_GLOBAL() asm volatile("fence.proxy.async.global;" ::: "memory")
#define BULK_G2S(dst, src, bar) \
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],128,[%2];" ::"r"(dst), "l"(src), "r"(bar) : "memory")
__global__ void mbarrier_ring_kernel(int* out) {
    __shared__ __align__(16) int slots[2][32];
    __shared__ __align__(8) unsigned long long bars[2];
    int lane = threadIdx.x;
    for (int tile = 0; tile < 4; ++tile) out[128 + tile * 32 + lane] = tile * 100 + lane;
    FENCE_PROXY_ASYNC_GLOBAL();
    __syncwarp();
    if (lane < 2) {
        MBARRIER_INIT(static_cast<unsigned>(__cvta_generic_to_shared(&bars[lane])), 1);
        FENCE_PROXY_ASYNC_SHARED();
    }
    __syncwarp();
    for (int tile = 0; tile < 4; ++tile) {
        int slot = tile % 2, phase = tile / 2;
        unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(&bars[slot]));
        if (lane == 0) {
            MBARRIER_EXPECT(a, 128);
            BULK_G2S(static_cast<unsigned>(__cvta_generic_to_shared(slots[slot])), out + 128 + tile * 32, a);
        }
        unsigned done;
        do {
            MBARRIER_WAIT(done, a, phase);
        } while (!done);
        out[tile * 32 + lane] = slots[slot][lane ^ 1];
        __syncwarp();
    }
}
int main() {
    int host[256]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    mbarrier_ring_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(128, [&](int i) { return host[i] == 100 * (i / 32) + (i % 32 ^ 1); });

    CUDA_CHECK(cudaFree(device));
}
