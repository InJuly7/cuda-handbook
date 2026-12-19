/* demo-meta
{
  "id": "sm90.ptx.tma.tensormap_replace",
  "title": "Device-side tensor map update",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "tma",
  "target": "sm_90a",
  "learned": false,
  "primitives": [
    "tensormap.replace.tile.global_address",
    "tensormap.replace.tile.global_dim",
    "tensormap.cp_fenceproxy",
    "fence.proxy.tensormap::generic.acquire",
    "tensormap.replace.tile.global_stride"
  ],
  "variants": [],
  "knowledge_points": [
    "Shared descriptor address, dimension and row byte stride are replaced, then published using a proxy fence and used by TMA with out-of-bounds zero fill."
  ],
  "prerequisites": [
    "sm90.ptx.tma.tma_load"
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
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes) : "memory")
#define MBARRIER_WAIT(done, addr, phase)                                                               \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" \
                 : "=r"(done)                                                                          \
                 : "r"(addr), "r"(phase)                                                               \
                 : "memory")
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define TENSORMAP_ADDRESS(shared, gmem) \
    asm volatile("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%0],%1;" ::"l"(shared), "l"(gmem) : "memory")
#define TENSORMAP_DIM(shared, dim, value) \
    asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0],%1,%2;" ::"l"(shared), "n"(dim), "r"(value) : "memory")
#define TENSORMAP_STRIDE(shared, dim, stride) \
    asm volatile("tensormap.replace.tile.global_stride.shared::cta.b1024.b64 [%0],%1,%2;" ::"l"(shared), "n"(dim), "l"(stride) : "memory")
#define TENSORMAP_PUBLISH(gmem, shared)                                                                                                           \
    asm volatile("tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [%0],[%1],128;" ::"l"(gmem), "l"(shared) \
                 : "memory")
#define TENSORMAP_ACQUIRE(gmem) asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0],128;" ::"l"(gmem) : "memory")
#define TMA_LOAD(dst, map, x, y, bar)                                                                                              \
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];" ::"r"(dst), \
                 "l"(map),                                                                                                         \
                 "r"(x),                                                                                                           \
                 "r"(y),                                                                                                           \
                 "r"(bar)                                                                                                          \
                 : "memory")
__global__ void tensormap_replace_kernel(const __grid_constant__ CUtensorMap original, int* data, CUtensorMap* published, int* out) {
    __shared__ __align__(128) CUtensorMap desc;
    __shared__ __align__(128) int tile[64];
    __shared__ __align__(8) unsigned long long b;
    unsigned long long sa = __cvta_generic_to_shared(&desc);
    unsigned ba = static_cast<unsigned>(__cvta_generic_to_shared(&b));
    if (threadIdx.x == 0) {
        desc = original;
        TENSORMAP_ADDRESS(sa, data);
        TENSORMAP_DIM(sa, 1, 2);
        TENSORMAP_STRIDE(sa, 0, 128ull);
        MBARRIER_INIT(ba, 1);
        FENCE_PROXY_ASYNC_SHARED();
    }
    __syncwarp();
    TENSORMAP_PUBLISH(published, sa);
    TENSORMAP_ACQUIRE(published);
    if (threadIdx.x == 0) {
        MBARRIER_EXPECT(ba, 256);
        TMA_LOAD(static_cast<unsigned>(__cvta_generic_to_shared(tile)), published, 0, 0, ba);
    }
    unsigned done;
    do {
        MBARRIER_WAIT(done, ba, 0);
    } while (!done);
    for (int i = threadIdx.x; i < 64; i += 32) out[i] = tile[i];
}
int main() {
    int h[64], out[64]{};
    for (int i = 0; i < 64; ++i) h[i] = i + 1;
    int *base = nullptr, *data = nullptr, *result = nullptr;
    CUtensorMap* published = nullptr;
    CUDA_CHECK(cudaMalloc(&base, sizeof(h)));
    CUDA_CHECK(cudaMalloc(&data, sizeof(h)));
    CUDA_CHECK(cudaMalloc(&result, sizeof(out)));
    CUDA_CHECK(cudaMalloc(&published, sizeof(CUtensorMap)));
    CUDA_CHECK(cudaMemcpy(data, h, sizeof(h), cudaMemcpyHostToDevice));
    alignas(64) CUtensorMap map{};
    uint64_t dims[] = {16, 4}, strides[] = {64};
    uint32_t box[] = {16, 4}, steps[] = {1, 1};
    CUDA_DRIVER_CHECK(cuTensorMapEncodeTiled(&map,
                                             CU_TENSOR_MAP_DATA_TYPE_INT32,
                                             2,
                                             base,
                                             dims,
                                             strides,
                                             box,
                                             steps,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_NONE,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    tensormap_replace_kernel<<<1, 32>>>(map, data, published, result);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out, result, sizeof(out), cudaMemcpyDeviceToHost));
    verify::generated(out, [](int i) { return i < 16 ? i + 1 : (i < 32 ? i + 17 : 0); });
    CUDA_CHECK(cudaFree(published));
    CUDA_CHECK(cudaFree(base));
    CUDA_CHECK(cudaFree(data));
    CUDA_CHECK(cudaFree(result));
}
