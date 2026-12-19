/* demo-meta
{
  "id": "sm90.ptx.synchronization.cluster_barrier_tx",
  "title": "Remote cluster mbarrier transaction",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "mbarrier.arrive.expect_tx.shared::cluster",
    "st.async.shared::cluster.mbarrier::complete_tx::bytes"
  ],
  "variants": [],
  "knowledge_points": [
    "A remote arrival registers four expected bytes; an asynchronous cluster store completes that transaction and releases the waiting CTA."
  ],
  "prerequisites": [
    "sm90.ptx.synchronization.cluster_barrier_remote",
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
#include <cooperative_groups.h>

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
#define MAPA_SHARED(dst, src, rank) asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(dst) : "r"(src), "r"(rank))
#define MBARRIER_REMOTE_EXPECT(addr, bytes) \
    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _,[%0],%1;" ::"r"(addr), "r"(bytes) : "memory")
#define ST_ASYNC_REMOTE(dst, value, bar) \
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0],%1,[%2];" ::"r"(dst), "r"(value), "r"(bar) : "memory")
#define MBARRIER_INIT_RELEASE() asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
__global__ void __cluster_dims__(2, 1, 1) cluster_barrier_tx_kernel(int* out) {
    __shared__ __align__(8) unsigned long long b;
    __shared__ unsigned value;
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(&b)), v = static_cast<unsigned>(__cvta_generic_to_shared(&value));
    if (threadIdx.x == 0) {
        MBARRIER_INIT(a, 1);
        MBARRIER_INIT_RELEASE();
        FENCE_PROXY_ASYNC_SHARED();
    }
    __syncthreads();
    auto cluster = cooperative_groups::this_cluster();
    cluster.sync();
    if (threadIdx.x == 0) {
        unsigned rb, rv, done;
        MAPA_SHARED(rb, a, 1 - blockIdx.x);
        MAPA_SHARED(rv, v, 1 - blockIdx.x);
        MBARRIER_REMOTE_EXPECT(rb, 4);
        ST_ASYNC_REMOTE(rv, 17 + blockIdx.x, rb);
        do {
            MBARRIER_WAIT(done, a, 0);
        } while (!done);
        out[blockIdx.x] = value;
    }
    cluster.sync();
}
int main() {
    int *p = nullptr, host[2]{};
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    cluster_barrier_tx_kernel<<<2, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    const int ref[] = {18, 17};
    verify::equal(host, ref);
    CUDA_CHECK(cudaFree(p));
}
