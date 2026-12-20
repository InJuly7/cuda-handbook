/* demo-meta
{
  "id": "sm80.ptx.async.cp_async_zero_fill",
  "title": "cp.async source-size zero fill",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cp.async.cg source-size"
  ],
  "variants": [],
  "knowledge_points": [
    "An eight-byte source size copies valid bytes and zero-fills the remainder of a 16-byte destination."
  ],
  "prerequisites": [
    "sm80.ptx.async.cp_async_cg"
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

#define CP_ASYNC_CG_ZFILL(dst, src, valid) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid) : "memory")
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;" ::: "memory")
__global__ void cp_async_zero_fill_kernel(unsigned* out) {
    __shared__ __align__(16) unsigned tile[32 * 4];
    int lane = threadIdx.x;
    unsigned* src = out + 32 * 4 + 4 * lane;
    for (int i = 0; i < 4; ++i) src[i] = i + 1 + lane;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(tile + 4 * lane));
    // 从 src 拷贝前 8 字节, 将 16 字节目标中的剩余 8 字节填充为 0.
    CP_ASYNC_CG_ZFILL(addr, src, 8);
    CP_ASYNC_WAIT_ALL();
    __syncwarp();
    for (int i = 0; i < 4; ++i) out[lane * 4 + i] = tile[lane * 4 + i];
}
int main() {
    unsigned host[256]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cp_async_zero_fill_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(128, [&](int i) { return host[i] == (i % 4 < 2 ? unsigned(i / 4 + i % 4 + 1) : 0u); });

    CUDA_CHECK(cudaFree(device));
}
