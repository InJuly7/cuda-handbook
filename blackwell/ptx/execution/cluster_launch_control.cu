/* demo-meta
{
  "id": "blackwell.ptx.execution.cluster_launch_control",
  "title": "Cluster launch cancellation",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "execution",
  "target": "sm_100a",
  "learned": false,
  "primitives": [
    "clusterlaunchcontrol.try_cancel",
    "clusterlaunchcontrol.query_cancel",
    "ld.shared.b128"
  ],
  "variants": [],
  "knowledge_points": [
    "Each original or successfully canceled CTA id is processed exactly once; a failed cancellation terminates the worker."
  ],
  "prerequisites": [
    "sm90.ptx.synchronization.mbarrier_parity",
    "sm80.combination.execution.persistent_work_queue"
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
#define CLC_TRY_CANCEL(resp, bar) \
    asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0],[%1];" ::"r"(resp), "r"(bar) : "memory")
#define CLC_QUERY(valid, id, resp)                                                                                                              \
    asm volatile(                                                                                                                               \
        "{ .reg .b128 r; .reg .pred p; ld.shared.b128 r,[%2]; clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p,r; selp.u32 %0,1,0,p; " \
        "mov.u32 %1,0; @p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1,r; fence.proxy.async.shared::cta; }"                 \
        : "=r"(valid), "=r"(id)                                                                                                                 \
        : "r"(resp)                                                                                                                             \
        : "memory")
__global__ void cluster_launch_control_kernel(int* out) {
    __shared__ __align__(16) uint4 response;
    __shared__ __align__(8) unsigned long long b;
    if (threadIdx.x == 0) {
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&b)), resp = static_cast<unsigned>(__cvta_generic_to_shared(&response));
        MBARRIER_INIT(addr, 1);
        FENCE_PROXY_ASYNC_SHARED();
        unsigned id = blockIdx.x, phase = 0;
        for (;;) {
            atomicAdd(out + id, 1);
            MBARRIER_EXPECT(addr, 16);
            CLC_TRY_CANCEL(resp, addr);
            unsigned done;
            do {
                MBARRIER_WAIT(done, addr, phase);
            } while (!done);
            unsigned valid;
            CLC_QUERY(valid, id, resp);
            if (!valid) break;
            phase ^= 1;
        }
    }
}
int main() {
    int *p = nullptr, host[1024]{};
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    CUDA_CHECK(cudaMemset(p, 0, sizeof(host)));
    cluster_launch_control_kernel<<<1024, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(p));
}
