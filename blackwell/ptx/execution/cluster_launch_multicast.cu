/* demo-meta
{
  "id": "blackwell.ptx.execution.cluster_launch_multicast",
  "title": "Multicast cluster launch cancellation",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "execution",
  "target": "sm_100a",
  "learned": false,
  "primitives": [
    "clusterlaunchcontrol.try_cancel.multicast::cluster::all"
  ],
  "variants": [],
  "knowledge_points": [
    "Both CTAs in a pair receive the same cancellation response, cooperatively claim a new pair and process every logical CTA once."
  ],
  "prerequisites": [
    "blackwell.ptx.execution.cluster_launch_control",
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
#define CLC_CANCEL_MULTICAST(resp, bar)                                                                                                       \
    asm volatile(                                                                                                                             \
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%0],[%1];" ::"r"(resp), \
        "r"(bar)                                                                                                                              \
        : "memory")
#define CLC_QUERY(valid, id, resp)                                                                                                                   \
    asm volatile(                                                                                                                                    \
        "{ .reg .b128 r; .reg .pred p; ld.shared.b128 r,[%2];clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p,r;selp.u32 %0,1,0,p;mov.u32 " \
        "%1,0;@p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1,r;fence.proxy.async.shared::cta;}"                                 \
        : "=r"(valid), "=r"(id)                                                                                                                      \
        : "r"(resp)                                                                                                                                  \
        : "memory")
__global__ void __cluster_dims__(2, 1, 1) cluster_launch_multicast_kernel(int* out) {
    __shared__ __align__(16) uint4 response;
    __shared__ __align__(8) unsigned long long b;
    __shared__ unsigned next, valid;
    auto cluster = cooperative_groups::this_cluster();
    unsigned rank = cluster.block_rank(), id = blockIdx.x - rank, phase = 0;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&b)), resp = static_cast<unsigned>(__cvta_generic_to_shared(&response));
    if (threadIdx.x == 0) {
        MBARRIER_INIT(addr);
        MBARRIER_INIT_RELEASE();
        FENCE_PROXY_ASYNC_SHARED();
    }
    cluster.sync();
    for (;;) {
        if (threadIdx.x == 0) {
            atomicAdd(out + id + rank, 1);
            MBARRIER_EXPECT(addr, 16);
        }
        cluster.sync();
        if (threadIdx.x == 0) {
            if (rank == 0) CLC_CANCEL_MULTICAST(resp, addr);
            unsigned done;
            do {
                MBARRIER_WAIT(done, addr, phase);
            } while (!done);
            unsigned ok, target;
            CLC_QUERY(ok, target, resp);
            next = target;
            valid = ok;
        }
        __syncthreads();
        if (!valid) break;
        id = next;
        phase ^= 1;
    }
    cluster.sync();
}
int main() {
    int *p = nullptr, host[1024]{};
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    CUDA_CHECK(cudaMemset(p, 0, sizeof(host)));
    cluster_launch_multicast_kernel<<<1024, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(p));
}
