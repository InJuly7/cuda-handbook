/* demo-meta
{
  "id": "sm80.cuda.synchronization.syncwarp",
  "title": "Warp synchronization",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__syncwarp"
  ],
  "variants": [],
  "knowledge_points": [
    "__syncwarp orders shared memory writes among participating lanes."
  ],
  "prerequisites": [
    "sm80.cuda.memory.shared_memory",
    "sm80.cuda.execution.warp_size"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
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

__global__ void syncwarp_kernel(const int* in, int* out) {
    __shared__ int s[32];
    s[threadIdx.x] = in[threadIdx.x];
    // mask 共 32 位, 从最低位 bit 0 到最高位 bit 31 分别对应 lane 0 到 lane 31.
    // 每一位为 1 表示对应 lane 参与同步, 0 表示不参与.
    // 0xffffffff 表示全部 32 个 lane, 0x0000ffff 表示 lane 0~15, 0x00000003 表示 lane 0~1.
    // 每个执行 __syncwarp(mask) 的 lane 自身对应的 bit 必须为 1.
    // mask 中所有尚未退出的 lane 必须执行对应的 __syncwarp(), 且 mask 相同.
    // 本实验需要整个 warp 同步, 因此使用 full-warp mask.
    // 同步参与的 lane, 保证它们此前写入 shared memory 的数据在同步后可见.
    __syncwarp(0xffffffff);
    // ^ 1 翻转 lane ID 的最低位, 相邻两个 lane 互相读取对方写入的数据.
    // 0 <=> 1, 2 <=> 3, ..., 30 <=> 31.
    out[threadIdx.x] = s[threadIdx.x ^ 1];

    /*
     * 错误用法, 不执行:
     * 假设整个 warp 的 32 个 lane 都执行下面这行代码.
     * mask 只选中了 lane 0 和 1, lane 2~31 调用时自己的 bit 为 0, 导致未定义行为.
     * nvcc 12.8.93 (sm_80) 实测编译通过, 错误发生在运行时.
     * __syncwarp(0x00000003);
     */

    /*
     * 正确用法:
     * 仅同步 lane 0 和 1 时, 使用条件限制调用范围.
     * if (threadIdx.x < 2) {
     *     __syncwarp(0x00000003);
     * }
     */
}

int main() {
    int* device = nullptr;
    int host[32]{};
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    syncwarp_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i ^ 1); });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
