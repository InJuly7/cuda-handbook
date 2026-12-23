/* demo-meta
{
  "id": "sm80.cuda.warp.any_sync",
  "title": "any sync",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "warp",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__any_sync"
  ],
  "variants": [],
  "knowledge_points": [
    "Any is true for every participating lane if at least one predicate is true."
  ],
  "prerequisites": [
    "sm80.cuda.warp.active_mask"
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

__global__ void any_sync_kernel(const int* in, int* out) {
    // __any_sync(mask, predicate) 判断参与 lane 中是否至少有一个满足条件.
    // mask: 参与投票的 lane 掩码, 0xffffffff 表示全部 32 个 lane.
    // mask 中每一位对应一个 lane, 被选中且未退出的 lane 必须以相同 mask 参与调用.
    // predicate: 当前 lane 提供的判断条件, 每个 lane 都独立计算.
    // 只有 lane 17 满足 threadIdx.x == 17, 所有参与 lane 均返回 1 (true).
    // 如果所有参与 lane 的 predicate 均为 false, 则返回 0 (false).
    out[threadIdx.x] = __any_sync(0xffffffff, in[threadIdx.x]);
}

int main() {
    int* device = nullptr;
    int host[32]{};
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i == 17;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    any_sync_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
