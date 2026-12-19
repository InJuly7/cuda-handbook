/* demo-meta
{
  "id": "sm90.ptx.synchronization.cluster_barrier_remote",
  "title": "Remote cluster mbarrier arrival",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "mapa.shared::cluster",
    "mbarrier.arrive.shared::cluster",
    "fence.mbarrier_init.release.cluster",
    "barrier.cluster.arrive.relaxed",
    "barrier.cluster.wait"
  ],
  "variants": [],
  "knowledge_points": [
    "Two CTAs map each other shared addresses and send a remote mbarrier arrival; each waits for its local phase to complete."
  ],
  "prerequisites": [
    "sm90.cuda.cluster.cluster_group",
    "sm90.ptx.synchronization.mbarrier_parity"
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

#define MBARRIER_INIT(addr) asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(addr) : "memory")
#define MBARRIER_INIT_RELEASE() asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
#define MAPA_SHARED(dst, src, rank) asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(dst) : "r"(src), "r"(rank))
#define MBARRIER_REMOTE_ARRIVE(addr) asm volatile("mbarrier.arrive.shared::cluster.b64 _,[%0];" ::"r"(addr) : "memory")
#define MBARRIER_WAIT(done, addr) \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],0;selp.u32 %0,1,0,p; }" : "=r"(done) : "r"(addr) : "memory")
#define CLUSTER_ARRIVE_RELAXED() asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory")
#define CLUSTER_WAIT() asm volatile("barrier.cluster.wait.aligned;" ::: "memory")
__global__ void __cluster_dims__(2, 1, 1) cluster_barrier_remote_kernel(int* out) {
    __shared__ __align__(8) unsigned long long b;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&b));
    if (threadIdx.x == 0) {
        MBARRIER_INIT(addr);
        MBARRIER_INIT_RELEASE();
    }
    __syncthreads();
    CLUSTER_ARRIVE_RELAXED();
    CLUSTER_WAIT();
    if (threadIdx.x == 0) {
        unsigned remote, done;
        MAPA_SHARED(remote, addr, 1 - blockIdx.x);
        MBARRIER_REMOTE_ARRIVE(remote);
        do {
            MBARRIER_WAIT(done, addr);
        } while (!done);
        out[blockIdx.x] = done;
    }
    __syncthreads();
    cooperative_groups::this_cluster().sync();
}
int main() {
    int *p = nullptr, host[2]{};
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    cluster_barrier_remote_kernel<<<2, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(p));
}
