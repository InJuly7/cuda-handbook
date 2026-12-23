/* demo-meta
{
  "id": "sm80.cuda.warp.ballot_sync",
  "title": "ballot sync",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "warp",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__ballot_sync"
  ],
  "variants": [],
  "knowledge_points": [
    "Ballot encodes predicate results into lane bits."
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

__global__ void ballot_sync_kernel(const int* in, unsigned* out) {
    // __ballot_sync(mask, predicate) 返回一个 32 位投票结果.
    // mask: 参与投票的 lane 掩码, 0xffffffff 表示全部 32 个 lane.
    // mask 中每一位对应一个 lane, 被选中且未退出的 lane 必须以相同 mask 参与调用.
    // predicate: 当前 lane 的判断条件, 为 true 时返回值对应的 bit 为 1.
    // lane 0~15 满足 threadIdx.x < 16, 其余不满足, 返回 0x0000ffff.
    // 所有参与 lane 得到相同的位掩码, 可用于统计满足条件的线程数量.
    out[threadIdx.x] = __ballot_sync(0xffffffff, in[threadIdx.x]);
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i < 16;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    ballot_sync_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0xffffu);
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
