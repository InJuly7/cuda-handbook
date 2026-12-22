/* demo-meta
{
  "id": "sm80.cuda.reduction.cub_block_reduce",
  "title": "CUB block reduction",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "reduction",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cub::BlockReduce",
    "BlockReduce::Sum"
  ],
  "variants": [],
  "knowledge_points": [
    "BlockReduce combines scalar values from two warps and returns the block total to lane zero."
  ],
  "prerequisites": [
    "sm80.combination.reduction.block_reduction"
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
#include <cub/block/block_reduce.cuh>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void cub_block_reduce_kernel(int* out) {
    // 将 BlockReduce 特化为 64 个线程的 collective, Sum 合并两个 warp 的值.
    using Reduce = cub::BlockReduce<int, 64>;
    __shared__ typename Reduce::TempStorage scratch;
    // BlockReduce<T,BLOCK_DIM_X> 的 Sum 对 block 内每线程一个输入归约; 只有 T0 的返回值有效.
    int x = Reduce(scratch).Sum(int(threadIdx.x + 1));
    if (threadIdx.x == 0) out[0] = x;
}
int main() {
    int host[1]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cub_block_reduce_kernel<<<1, 64>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::require(host[0] == 64 * 65 / 2);

    CUDA_CHECK(cudaFree(device));
}
