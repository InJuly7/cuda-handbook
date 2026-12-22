/* demo-meta
{
  "id": "sm80.combination.async.cp_async_double_buffer",
  "title": "Two-stage cp.async pipeline",
  "stage": "sm80",
  "kind": "combination",
  "topic": "async",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Wait-group 1 exposes the oldest committed tile while the newer group can remain pending; the final wait exposes the second tile."
  ],
  "prerequisites": [
    "sm80.ptx.async.cp_async"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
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

// cp.async.ca.shared.global [dst],[src],4: 以 4 字节粒度从 global 异步拷贝到 shared, 使用 L1/L2 缓存.
// "r"/"l" 对应 32 位 shared 和 64 位 global 地址.
#define CP_ASYNC_CA(dst, src) asm volatile("cp.async.ca.shared.global [%0],[%1],4;" ::"r"(dst), "l"(src) : "memory")
// commit_group 将此前未提交拷贝组成线程私有的 group; wait_group N 允许最近 N 组仍 pending.
// "n" 指定立即数 N, memory clobber 约束编译器的内存访问排序.
#define CP_ASYNC_COMMIT() asm volatile("cp.async.commit_group;" ::: "memory")
#define CP_ASYNC_WAIT(n) asm volatile("cp.async.wait_group %0;" ::"n"(n) : "memory")
__global__ void cp_async_double_buffer_kernel(int* out) {
    __shared__ int tile[2][32];
    int i = threadIdx.x;
    out[64 + i] = i + 7;
    out[96 + i] = 3 * i + 1;
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(&tile[0][i]));
    unsigned b = static_cast<unsigned>(__cvta_generic_to_shared(&tile[1][i]));
    // 先提交 tile[0] 再提交 tile[1], 本例两个 group 分别对应两个独立 shared buffer.
    CP_ASYNC_CA(a, out + 64 + i);
    CP_ASYNC_COMMIT();
    CP_ASYNC_CA(b, out + 96 + i);
    CP_ASYNC_COMMIT();
    // 最早提交的 group 已完成, 消费第一个 tile 时第二个 tile 仍可处于 pending 状态.
    CP_ASYNC_WAIT(1);
    __syncwarp();
    out[i] = tile[0][i ^ 1];
    // 等待剩余 group 完成后再消费第二个 buffer.
    CP_ASYNC_WAIT(0);
    __syncwarp();
    out[32 + i] = tile[1][i ^ 1];
}
int main() {
    int host[128]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cp_async_double_buffer_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return host[i] == (i ^ 1) + 7 && host[32 + i] == 3 * (i ^ 1) + 1; });

    CUDA_CHECK(cudaFree(device));
}
