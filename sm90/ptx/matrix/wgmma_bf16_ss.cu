/* demo-meta
{
  "id": "sm90.ptx.matrix.wgmma_bf16_ss",
  "title": "WGMMA bf16.bf16",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_90a",
  "learned": false,
  "primitives": [
    "wgmma.mma_async.f32.bf16.bf16"
  ],
  "variants": [
    "m64n8k16",
    "m64n16k16",
    "m64n24k16",
    "m64n32k16",
    "m64n40k16",
    "m64n64k16",
    "m64n128k16"
  ],
  "knowledge_points": [
    "A full 128-thread warpgroup accumulates two shared-memory matrices and waits before reading its four FP32 registers."
  ],
  "prerequisites": [
    "sm90.ptx.matrix.wgmma_ss"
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
#include <cuda_bf16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
#define WGMMA_COMMIT() asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory")
#define WGMMA_WAIT() asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory")
#define WGMMA_FENCE_ACC(c0, c1, c2, c3) asm volatile("" : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3))
__device__ unsigned long long descriptor(const void* p) { return (__cvta_generic_to_shared(p) >> 4) | (8ull << 16) | (16ull << 32); }
#define WGMMA_MMA(c0, c1, c2, c3, da, db)                                                                                                \
    asm volatile("{.reg .pred p;setp.ne.u32 p,1,0;wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3},%4,%5,p,1,1, 0, 0;}" \
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)                                                                                \
                 : "l"(da), "l"(db)                                                                                                      \
                 : "memory")
__global__ void wgmma_bf16_ss_kernel(int* out) {
    __shared__ __align__(128) __nv_bfloat16 A[64 * 16], B[8 * 16];
    int t = threadIdx.x;
    for (int i = t; i < 64 * 16; i += 128) A[i] = __float2bfloat16(1.f);
    for (int i = t; i < 8 * 16; i += 128) B[i] = __float2bfloat16(2.f);
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    float c0 = 1, c1 = 1, c2 = 1, c3 = 1;
    auto da = descriptor(A), db = descriptor(B);
    WGMMA_FENCE_ACC(c0, c1, c2, c3);
    WGMMA_FENCE();
    WGMMA_MMA(c0, c1, c2, c3, da, db);
    WGMMA_COMMIT();
    WGMMA_WAIT();
    WGMMA_FENCE_ACC(c0, c1, c2, c3);
    out[t] = c0 == 33 && c1 == 33 && c2 == 33 && c3 == 33;
}
int main() {
    int host[128]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    wgmma_bf16_ss_kernel<<<1, 128>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);

    CUDA_CHECK(cudaFree(device));
}
