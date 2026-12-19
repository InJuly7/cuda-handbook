/* demo-meta
{
  "id": "sm90.ptx.matrix.wgmma_rs",
  "title": "WGMMA register/shared",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_90a",
  "learned": false,
  "primitives": [
    "wgmma.mma_async.rs"
  ],
  "variants": [
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16",
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16",
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16"
  ],
  "knowledge_points": [
    "All 128 warpgroup lanes participate; all accumulator values match 16*1*2+1.",
    "Fence, group commit and wait establish the async register lifetime."
  ],
  "prerequisites": [
    "sm90.ptx.matrix.wgmma_ss"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ],
  "warp_reason": "WGMMA requires one 128-thread warpgroup."
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#include <cuda_fp16.h>
__device__ unsigned long long descriptor(const void* p) {
    unsigned long long address = __cvta_generic_to_shared(p);
    return (address >> 4) | (8ull << 16) | (16ull << 32);
}
__global__ void wgmma_rs_kernel(int* out) {
    __shared__ __align__(128) __half sb[8 * 16];
    for (int i = threadIdx.x; i < 8 * 16; i += 128) sb[i] = __float2half(2);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    float c0 = 1, c1 = 1, c2 = 1, c3 = 1;
    unsigned long long db = descriptor(sb);
    asm volatile("" : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3));
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");

    unsigned a = 0x3c003c00;
    asm volatile(
        "{ .reg .pred p; setp.ne.u32 p, 1, 0;"
        " wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16"
        " {%0,%1,%2,%3}, {%4,%4,%4,%4}, %5, p, 1, 1, 0; }"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a), "l"(db)
        : "memory");

    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    asm volatile("" : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3));
    out[threadIdx.x] = c0 == 33 && c1 == 33 && c2 == 33 && c3 == 33;
}
int main() {
    int *device = nullptr, host[128]{};
    check(cudaMalloc(&device, sizeof(host)));
    wgmma_rs_kernel<<<1, 128>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    check(cudaFree(device));
}
