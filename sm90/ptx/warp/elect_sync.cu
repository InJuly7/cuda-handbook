/* demo-meta
{
  "id": "sm90.ptx.warp.elect_sync",
  "title": "Warp leader election",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "warp",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "elect.sync"
  ],
  "variants": [],
  "knowledge_points": [
    "Each participating warp elects exactly one lane for a single issuer operation."
  ],
  "prerequisites": [
    "sm80.cuda.warp.reduce_add_sync"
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

// elect.sync leader|p, membermask 从参与的 lane 中选出一个 leader, p 只在获选 lane 为 true.
// _ 丢弃 leader 编号; selp 将 p 转为 0/1, "r" 为 32 位 mask, "=r" 为返回值.
#define ELECT_SYNC(selected, mask) asm volatile("{ .reg .pred p; elect.sync _|p,%1; selp.u32 %0,1,0,p; }" : "=r"(selected) : "r"(mask))
__global__ void elect_sync_kernel(int* out) {
    unsigned selected;
    ELECT_SYNC(selected, 0xffffffffu);
    // 所有 32 个 lane 使用同一 full mask, reduce_add 汇总获选标志, 应恰好为 1.
    int sum = __reduce_add_sync(0xffffffff, selected);
    out[threadIdx.x] = sum;
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    elect_sync_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);

    CUDA_CHECK(cudaFree(device));
}
