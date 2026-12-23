/* demo-meta
{
  "id": "sm80.cuda.reduction.cub_block_reduce",
  "title": "CUB block reduction",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "reduction",
  "target": "sm_80",
  "learned": true,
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

__global__ void cub_block_reduce_kernel(const int* in, int* out) {
    // cub::BlockReduce<T,BLOCK_DIM_X>
    // 声明一个 block 级归约, T=int, BLOCK_DIM_X=64 (2 个 warp).
    // 64 个线程共同调用 Sum, 各自提供一个输入值, CUB 在整个 block 范围内求和.
    using Reduce = cub::BlockReduce<int, 64>;
    // CUB 算法所需的 shared 临时空间.
    __shared__ typename Reduce::TempStorage scratch;
    // T0,T1,...,T63 的输入分别为 1,2,...,64.
    // 数学上前 32 项和为 528, 后 32 项和为 1552, 合计 2080.
    // Sum 的有效返回值只属于 block 内 T0, 因此只有 T0 将结果写到 out[0].
    int x = Reduce(scratch).Sum(in[threadIdx.x]);
    if (threadIdx.x == 0) out[0] = x;
}
int main() {
    int host[1]{}, *device = nullptr;
    int host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cub_block_reduce_kernel<<<1, 64>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::require(host[0] == 64 * 65 / 2);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
