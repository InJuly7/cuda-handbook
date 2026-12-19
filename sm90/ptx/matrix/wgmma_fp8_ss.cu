/* demo-meta
{
  "id": "sm90.ptx.matrix.wgmma_fp8_ss",
  "title": "WGMMA e4m3.e4m3",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_90a",
  "learned": false,
  "primitives": [
    "wgmma.mma_async.f32.e4m3.e4m3"
  ],
  "variants": [
    "m64n8k32",
    "m64n16k32",
    "m64n24k32",
    "m64n32k32",
    "m64n48k32",
    "m64n64k32",
    "m64n96k32",
    "m64n128k32"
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
#include <cuda_fp8.h>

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
#define WGMMA_MMA(c0, c1, c2, c3, da, db)                                                                                          \
    asm volatile("{.reg .pred p;setp.ne.u32 p,1,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3},%4,%5,p,1,1;}" \
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)                                                                          \
                 : "l"(da), "l"(db)                                                                                                \
                 : "memory")
__global__ void wgmma_fp8_ss_kernel(int* out) {
    __shared__ __align__(128) __nv_fp8_e4m3 A[64 * 32], B[8 * 32];
    int t = threadIdx.x;
    for (int i = t; i < 64 * 32; i += 128) A[i] = __nv_fp8_e4m3(1.f);
    for (int i = t; i < 8 * 32; i += 128) B[i] = __nv_fp8_e4m3(2.f);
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
    out[t] = c0 == 65 && c1 == 65 && c2 == 65 && c3 == 65;
}
int main() {
    int host[128]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    wgmma_fp8_ss_kernel<<<1, 128>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);

    CUDA_CHECK(cudaFree(device));
}
