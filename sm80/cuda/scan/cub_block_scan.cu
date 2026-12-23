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

__global__ void cub_block_scan_kernel(const int* in, int* out) {
    // cub::BlockScan<T,BLOCK_DIM_X> 声明一个 block 级前缀和计算, T=int, BLOCK_DIM_X=64.
    // 64 个线程必须共同调用该接口, 每个线程提供一个输入, 并得到属于自己的前缀和.
    using Scan = cub::BlockScan<int, 64>;
    // CUB 算法内部用于线程间交换的 shared 临时空间.
    __shared__ typename Scan::TempStorage scratch;
    int x = in[threadIdx.x], prefix, total;
    // ExclusiveSum(x,prefix,total): x 为本线程输入, prefix 为其之前所有线程的输入和 (不包含 x).
    // total 是 64 个线程输入的总和, 每个线程都得到此值, 由 T0 写入 out[64].
    // thread:   T0 T1 T2 T3 T4 T5 T6 ... T63
    // x:         1  2  3  1  2  3  1 ...   1
    // prefix:    0  1  3  6  7  9 12 ... 126
    // total = 21*(1+2+3)+1 = 127, T0 的 prefix 为 0 (前面没有线程).
    Scan(scratch).ExclusiveSum(x, prefix, total);
    out[threadIdx.x] = prefix;
    if (threadIdx.x == 0) out[64] = total;
}
int main() {
    int host[65]{}, *device = nullptr;
    int host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i % 3 + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cub_block_scan_kernel<<<1, 64>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    int sum = 0;
    for (int i = 0; i < 64; ++i) {
        verify::require(host[i] == sum);
        sum += host_in[i];
    }
    verify::require(host[64] == sum);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
