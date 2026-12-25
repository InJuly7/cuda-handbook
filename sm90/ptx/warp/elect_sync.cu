/* demo-meta
{
  "id": "sm90.ptx.warp.elect_sync",
  "title": "Warp leader election",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "warp",
  "target": "sm_90",
  "learned": true,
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

// CUDA_CHECK(call) 检查 CUDA Runtime API 的返回值.
// 只执行一次 call, 失败时打印文件名, 行号和错误信息, 然后退出程序.
// call 返回 cudaError_t 的表达式, cudaSuccess 表示调用成功.
#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// elect.sync d|p, membermask; 从参与的 lane 中选出唯一的 leader.
// mask 相同时选出的 leader 相同. 所有参与线程得到 leader 编号, selp.u32 将各自的谓词 p 转为 selected.
// leader   (%0, "=r") 32 位输出寄存器, 保存当选的 lane 编号, 范围为 0~31.
// selected (%1, "=r") 32 位输出寄存器, 当选线程得到 1, 其余参与线程得到 0.
// mask     (%2, "r")  32 位输入寄存器, 第 i 位为 1 表示 lane i 参与选举.
#define ELECT_SYNC(leader, selected, mask) \
    asm volatile("{ .reg .pred p; elect.sync %0|p,%2; selp.u32 %1,1,0,p; }" : "=r"(leader), "=r"(selected) : "r"(mask))

struct Result {
    unsigned leader[32];
    unsigned selected[32];
    unsigned sum[32];
};

__global__ void elect_sync_kernel(Result* out) {
    unsigned leader, selected;
    // T0~T31 全部参加选举. 若 T7 当选, 所有线程都得到 leader=7, 只有 T7 得到 selected=1, 其余线程 selected = 0.
    ELECT_SYNC(leader, selected, 0xffffffffu);
    // Ti 写入自己的结果. 32 个 selected 相加后, 所有线程都应得到 sum=1.
    unsigned i = threadIdx.x;
    out->leader[i] = leader;
    out->selected[i] = selected;
    out->sum[i] = __reduce_add_sync(0xffffffffu, selected);
}

int main() {
    Result host{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    elect_sync_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&host, device, sizeof(host), cudaMemcpyDeviceToHost));
    unsigned leader = host.leader[0];
    verify::all_equal(host.leader, leader);
    verify::generated(host.selected, [leader](unsigned i) { return i == leader ? 1u : 0u; });
    verify::all_equal(host.sum, 1u);
    CUDA_CHECK(cudaFree(device));
}
