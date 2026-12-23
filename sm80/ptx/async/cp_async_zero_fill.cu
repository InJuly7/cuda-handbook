/* demo-meta
{
  "id": "sm80.ptx.async.cp_async_zero_fill",
  "title": "cp.async source-size zero fill",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_80",
  "learned": true,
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

// cp.async.cg.shared.global [dst], [src], cp-size, src-size: .cg 仅使用 L2, cp-size 固定为 16 字节.
// src-size 指定实际有效源字节数, 剩余目标字节补 0; 地址按拷贝粒度对齐.
// "r" 传入 32 位 shared 地址与 src-size, "l" 传入 64 位 global 地址; memory clobber 约束编译器重排.
#define CP_ASYNC_CG_ZFILL(dst, src, valid) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid) : "memory")
// wait_all 等价于 commit_group + wait_group 0, 等待本线程的 cp.async 拷贝完成.
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;" ::: "memory")
__global__ void cp_async_zero_fill_kernel(const unsigned* in, unsigned* out) {
    __shared__ __align__(16) unsigned tile[32 * 4];
    int lane = threadIdx.x;
    const unsigned* src = in + 4 * lane;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(tile + 4 * lane));
    // 从 src 拷贝前 8 字节, 将 16 字节目标中的剩余 8 字节填充为 0.
    CP_ASYNC_CG_ZFILL(addr, src, 8);
    CP_ASYNC_WAIT_ALL();
    __syncwarp();
    for (int i = 0; i < 4; ++i) out[lane * 4 + i] = tile[lane * 4 + i];
}
int main() {
    unsigned host[128]{}, *device = nullptr;
    unsigned host_in[128];
    for (int i = 0; i < 128; ++i) host_in[i] = i / 4 + i % 4 + 1;
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cp_async_zero_fill_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(128, [&](int i) { return host[i] == (i % 4 < 2 ? unsigned(i / 4 + i % 4 + 1) : 0u); });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
