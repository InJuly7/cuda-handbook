/* demo-meta
{
  "id": "blackwell.ptx.tma.tma_2cta_load",
  "title": "CTA-pair TMA load",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "tma",
  "target": "sm_100a",
  "learned": false,
  "primitives": [
    "cp.async.bulk.tensor.2d.cta_group::2"
  ],
  "variants": [],
  "knowledge_points": [
    "Two CTA-local tensor loads use the leader CTA barrier to track their combined transaction byte count."
  ],
  "prerequisites": [
    "sm90.ptx.tma.tma_load",
    "sm90.ptx.synchronization.cluster_barrier_tx"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
  ],
  "driver_api": true
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cstdint>
#include <cooperative_groups.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define CUDA_DRIVER_CHECK(call)                                                                                    \
    do {                                                                                                           \
        CUresult err = (call);                                                                                     \
        if (err != CUDA_SUCCESS) {                                                                                 \
            const char* name = nullptr;                                                                            \
            cuGetErrorName(err, &name);                                                                            \
            std::fprintf(stderr, "CUDA driver error at %s:%d: %s\n", __FILE__, __LINE__, name ? name : "unknown"); \
            std::exit(EXIT_FAILURE);                                                                               \
        }                                                                                                          \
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
#define MAPA_SHARED(dst, src, rank) asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(dst) : "r"(src), "r"(rank))
#define TMA_2CTA_LOAD(dst, map, x, y, bar)                                                                                                      \
    asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];" ::"r"(dst), \
                 "l"(map),                                                                                                                      \
                 "r"(x),                                                                                                                        \
                 "r"(y),                                                                                                                        \
                 "r"(bar)                                                                                                                       \
                 : "memory")
__global__ void __cluster_dims__(2, 1, 1) tma_2cta_load_kernel(const __grid_constant__ CUtensorMap map, int* out) {
    __shared__ __align__(128) int tile[64];
    __shared__ __align__(8) unsigned long long b;
    auto cluster = cooperative_groups::this_cluster();
    unsigned rank = cluster.block_rank();
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&b)), dst = static_cast<unsigned>(__cvta_generic_to_shared(tile));
    if (threadIdx.x == 0) {
        MBARRIER_INIT(addr);
        MBARRIER_INIT_RELEASE();
        FENCE_PROXY_ASYNC_SHARED();
        if (rank == 0) MBARRIER_EXPECT(addr, 512);
    }
    cluster.sync();
    if (threadIdx.x == 0) {
        unsigned leader;
        MAPA_SHARED(leader, addr, 0);
        TMA_2CTA_LOAD(dst, &map, 0, rank * 4, leader);
        if (rank == 0) {
            unsigned done;
            do {
                MBARRIER_WAIT(done, addr, 0);
            } while (!done);
        }
    }
    cluster.sync();
    for (int i = threadIdx.x; i < 64; i += 32) out[rank * 64 + i] = tile[i];
    cluster.sync();
}
int main() {
    int host[128], result[128]{};
    for (int i = 0; i < 128; ++i) host[i] = i + 1;
    int *p = nullptr, *q = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    CUDA_CHECK(cudaMalloc(&q, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(p, host, sizeof(host), cudaMemcpyHostToDevice));
    alignas(64) CUtensorMap map{};
    uint64_t dims[] = {16, 8}, stride[] = {64};
    uint32_t box[] = {16, 4}, step[] = {1, 1};
    CUDA_DRIVER_CHECK(cuTensorMapEncodeTiled(&map,
                                             CU_TENSOR_MAP_DATA_TYPE_INT32,
                                             2,
                                             p,
                                             dims,
                                             stride,
                                             box,
                                             step,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_NONE,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    tma_2cta_load_kernel<<<2, 32>>>(map, q);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, q, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, host);
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(q));
}
