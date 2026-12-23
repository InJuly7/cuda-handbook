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

// elect.sync leader|p,membermask 从 mask 指定的 lane 中选出唯一 leader, 所有参与 lane 得到相同的 leader 编号.
// p 仅在被选中的 lane 为 true, 其他为 false, leader 的具体编号不需要由调用者指定.
// _ 丢弃 leader 编号, selp 将谓词转为 selected=1/0, %0=selected ("=r"), %1=membermask ("r", 32 位掩码).
#define ELECT_SYNC(selected, mask) asm volatile("{ .reg .pred p; elect.sync _|p,%1; selp.u32 %0,1,0,p; }" : "=r"(selected) : "r"(mask))
__global__ void elect_sync_kernel(int* out) {
    unsigned selected;
    // bit i 对应 Ti, 0xffffffff 表示 32 个 lane 全部参加选举, 恰好一个 lane 的 selected=1.
    ELECT_SYNC(selected, 0xffffffffu);
    // 例如若 T0 被选中, selected 为 [1,0,0,...]; 选中哪个 lane 均由指令决定.
    // __reduce_add_sync 把 32 个 selected 相加并把和返回给每个 lane, 结果必须为 1.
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
