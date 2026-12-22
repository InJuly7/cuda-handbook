/* demo-meta
{
  "id": "sm80.cuda.scan.cub_block_scan",
  "title": "CUB block exclusive scan",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "scan",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cub::BlockScan",
    "BlockScan::ExclusiveSum"
  ],
  "variants": [],
  "knowledge_points": [
    "BlockScan yields exclusive per-thread offsets and the block aggregate across multiple warps."
  ],
  "prerequisites": [
    "sm80.combination.scan.scan_hierarchical"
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
#include <cub/block/block_scan.cuh>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void cub_block_scan_kernel(int* out) {
    // 将 BlockScan 特化为 64 个线程的 collective, exclusive 结果表示当前线程之前的元素和.
    using Scan = cub::BlockScan<int, 64>;
    __shared__ typename Scan::TempStorage scratch;
    int x = threadIdx.x % 3 + 1, prefix, total;
    // TempStorage 由全 block 共享; ExclusiveSum(x,prefix,total) 返回本线程之前的前缀和与 block 总和.
    // 全部 64 个线程参与 collective, 本例由 T0 额外写出 total.
    Scan(scratch).ExclusiveSum(x, prefix, total);
    out[threadIdx.x] = prefix;
    if (threadIdx.x == 0) out[64] = total;
}
int main() {
    int host[65]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cub_block_scan_kernel<<<1, 64>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    int sum = 0;
    for (int i = 0; i < 64; ++i) {
        verify::require(host[i] == sum);
        sum += i % 3 + 1;
    }
    verify::require(host[64] == sum);

    CUDA_CHECK(cudaFree(device));
}
