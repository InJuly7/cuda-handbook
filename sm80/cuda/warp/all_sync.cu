/* demo-meta
{
  "id": "sm80.cuda.warp.all_sync",
  "title": "all sync",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "warp",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__all_sync"
  ],
  "variants": [],
  "knowledge_points": [
    "All is false for every participating lane when one predicate is false."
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

__global__ void all_sync_kernel(const int* in, int* out) {
    // __all_sync(mask, predicate) 判断参与 lane 是否全部满足条件.
    // mask: 参与投票的 lane 掩码, 0xffffffff 表示全部 32 个 lane.
    // mask 中每一位对应一个 lane, 被选中且未退出的 lane 必须以相同 mask 参与调用.
    // predicate: 当前 lane 提供的判断条件, 每个 lane 都独立计算.
    // lane 0~30 满足 threadIdx.x < 31, 但 lane 31 不满足, 所有参与 lane 返回 0.
    // 只有所有参与 lane 的 predicate 都为 true, 才返回非 0 (true).
    out[threadIdx.x] = __all_sync(0xffffffff, in[threadIdx.x]);
}

int main() {
    int* device = nullptr;
    int host[32]{};
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i < 31;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    all_sync_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0);
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
