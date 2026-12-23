/* demo-meta
{
  "id": "sm80.cuda.warp.shfl_sync",
  "title": "shfl sync",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "warp",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__shfl_sync"
  ],
  "variants": [],
  "knowledge_points": [
    "A source lane broadcasts its register to all participating lanes."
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

__global__ void shfl_sync_kernel(const int* in, int* out) {
    // shfl = Shuffle, 在同一个 warp 内直接交换各 lane 的寄存器值.
    // __shfl_sync(mask, value, srcLane, width = warpSize)
    // 1. mask: 参与交换的 lane 掩码, bit i 对应 lane i. 0xffffffff 表示全部 32 个 lane.
    //    调用线程自身和读取的源 lane 均须参与, mask 选中的未退出 lane 必须使用相同 mask 调用.
    // 2. value: 当前 lane 提供的值, 这里每个 lane 提供自己的 threadIdx.x.
    //    可以传入待交换的标量值, 如 int 或 float.
    // 3. srcLane: 当前 lane 想读取的源 lane ID, 这里所有 lane 都读取 lane 7 的值 7.
    //    不同 lane 可以指定不同的 srcLane, 实现广播或交换数据.
    // 4. width: 可选参数, 默认 32, 可用 2 的幂将 warp 划分为独立的子组, srcLane 为组内索引.
    out[threadIdx.x] = __shfl_sync(0xffffffff, in[threadIdx.x], 7);

    /*
     * 正确用法:
     * 更换 value, 广播 lane 7 提供的值 70.
     * out[threadIdx.x] = __shfl_sync(0xffffffff, int(threadIdx.x) * 10, 7);
     *
     * 更换 srcLane, 每个 lane 读取相邻 lane 的值, 0 <=> 1, 2 <=> 3, ..., 30 <=> 31.
     * out[threadIdx.x] = __shfl_sync(0xffffffff, int(threadIdx.x), threadIdx.x ^ 1);
     *
     * 更换 mask, 仅 lane 0~7 参与, 并读取 lane 7 提供的值.
     * if (threadIdx.x < 8) {
     *     out[threadIdx.x] = __shfl_sync(0x000000ff, int(threadIdx.x), 7);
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

    shfl_sync_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 7);
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
