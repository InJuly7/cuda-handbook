/* demo-meta
{
  "id": "sm90.combination.async.warp_specialized_pipeline",
  "title": "Warp-specialized producer and consumer ring",
  "stage": "sm90",
  "kind": "combination",
  "topic": "async",
  "target": "sm_90",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A producer warp issues bulk copies into alternating slots while a consumer warpgroup waits for ready parity and returns the slot through a second barrier."
  ],
  "prerequisites": [
    "sm90.combination.async.mbarrier_ring",
    "sm80.ptx.synchronization.named_warpgroup_barrier"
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

#define MBARRIER_INIT(addr) asm volatile("mbarrier.init.shared.b64 [%0],1;" ::"r"(addr) : "memory")
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],%1;" ::"r"(addr), "r"(bytes) : "memory")
#define MBARRIER_ARRIVE(addr) asm volatile("mbarrier.arrive.shared.b64 _,[%0];" ::"r"(addr) : "memory")
#define MBARRIER_WAIT(done, addr, phase) \
    asm volatile("{.reg .pred p;mbarrier.try_wait.parity.shared.b64 p,[%1],%2;selp.u32 %0,1,0,p;}" : "=r"(done) : "r"(addr), "r"(phase) : "memory")
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define BULK_G2S(dst, src, bar) \
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],128,[%2];" ::"r"(dst), "l"(src), "r"(bar) : "memory")
#define CONSUMER_SYNC() asm volatile("barrier.cta.sync 1,128;" ::: "memory")
__device__ void pipeline_wait(unsigned addr, unsigned phase) {
    unsigned done;
    do {
        MBARRIER_WAIT(done, addr, phase);
    } while (!done);
}
__global__ void warp_specialized_pipeline_kernel(const int* input, int* out) {
    __shared__ __align__(16) int slots[2][32];
    __shared__ __align__(8) unsigned long long ready[2], free[2];
    int t = threadIdx.x;
    if (t < 2) {
        MBARRIER_INIT(static_cast<unsigned>(__cvta_generic_to_shared(&ready[t])));
        MBARRIER_INIT(static_cast<unsigned>(__cvta_generic_to_shared(&free[t])));
        FENCE_PROXY_ASYNC_SHARED();
    }
    __syncthreads();
    if (t == 128) {
        for (int tile = 0; tile < 4; ++tile) {
            int slot = tile % 2, phase = tile / 2;
            unsigned r = static_cast<unsigned>(__cvta_generic_to_shared(&ready[slot])),
                     f = static_cast<unsigned>(__cvta_generic_to_shared(&free[slot]));
            if (tile >= 2) pipeline_wait(f, phase - 1);
            MBARRIER_EXPECT(r, 128);
            BULK_G2S(static_cast<unsigned>(__cvta_generic_to_shared(slots[slot])), input + 32 * tile, r);
        }
    }
    if (t < 128) {
        for (int tile = 0; tile < 4; ++tile) {
            int slot = tile % 2, phase = tile / 2;
            unsigned r = static_cast<unsigned>(__cvta_generic_to_shared(&ready[slot]));
            pipeline_wait(r, phase);
            if (t < 32) out[32 * tile + t] = 2 * slots[slot][t ^ 1];
            CONSUMER_SYNC();
            if (t == 0) MBARRIER_ARRIVE(static_cast<unsigned>(__cvta_generic_to_shared(&free[slot])));
        }
    }
}
int main() {
    int h[128], result[128]{};
    for (int i = 0; i < 128; ++i) h[i] = i + 1;
    int *p = nullptr, *q = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(h)));
    CUDA_CHECK(cudaMalloc(&q, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(p, h, sizeof(h), cudaMemcpyHostToDevice));
    warp_specialized_pipeline_kernel<<<1, 160>>>(p, q);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, q, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [](int i) { return 2 * ((i ^ 1) + 1); });
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(q));
}
