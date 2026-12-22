/* demo-meta
{
  "id": "sm90.ptx.async.bulk_store",
  "title": "Bulk shared to global copy",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "cp.async.bulk.global.shared::cta",
    "cp.async.bulk.commit_group",
    "cp.async.bulk.wait_group"
  ],
  "variants": [
    "cp.async.bulk.global.shared::cta.bulk_group"
  ],
  "knowledge_points": [
    "Generic shared writes are published to the async proxy by fence; commit and wait complete the bulk store."
  ],
  "prerequisites": [
    "sm90.ptx.async.bulk_load"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// fence.proxy.async.shared::cta 建立 CTA shared 的 generic/async proxy 访问顺序, memory clobber 约束编译器重排.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// cp.async.bulk.global.shared::cta.bulk_group [dst],[src],size: shared -> global 整块异步拷贝.
// "l" 为 64 位 global 地址, "r" 为 32 位 shared 地址, "n" 为立即数字节数 (16 的倍数).
#define CP_ASYNC_BULK_S2G(dst, src, bytes) \
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "n"(bytes) : "memory")
// commit_group 将本线程未提交的 bulk 操作组成一组; wait_group N 等待除最近 N 组外的所有组完成.
#define CP_ASYNC_BULK_COMMIT_GROUP() asm volatile("cp.async.bulk.commit_group;" ::: "memory")
#define CP_ASYNC_BULK_WAIT_GROUP(n) asm volatile("cp.async.bulk.wait_group %0;" ::"n"(n) : "memory")

__global__ void bulk_store_kernel(const int* input, int* output) {
    __shared__ __align__(16) int s[32];
    s[threadIdx.x] = input[threadIdx.x];
    // 每个线程将 generic proxy 的 shared 写发布到 async proxy, 再通过 CTA 同步让 T0 发起 bulk store.
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(s));
        CP_ASYNC_BULK_S2G(output, addr, 128);
        CP_ASYNC_BULK_COMMIT_GROUP();
        CP_ASYNC_BULK_WAIT_GROUP(0);
    }
}

int main() {
    int source[32], result[32]{};
    for (int i = 0; i < 32; ++i) source[i] = i * 3 + 1;
    int *input = nullptr, *output = nullptr;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));

    bulk_store_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, source);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
