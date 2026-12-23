/* demo-meta
{
  "id": "sm80.cuda.synchronization.cooperative_block",
  "title": "Cooperative thread block",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cooperative_groups::this_thread_block",
    "thread_block::sync"
  ],
  "variants": [],
  "knowledge_points": [
    "A thread block group reports rank and size; its sync makes preceding shared writes visible to other members."
  ],
  "prerequisites": [
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    513
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cooperative_groups.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

namespace cg = cooperative_groups;
__global__ void cooperative_block_kernel(const int* in, int* out) {
    __shared__ int tile[32];
    // cg::this_thread_block() 返回当前 block 的 cooperative group, 包含 T0~T31.
    auto block = cg::this_thread_block();
    // thread_rank() 返回线程在 group 内的线性编号, size() 返回 group 的线程总数 32.
    unsigned rank = block.thread_rank();
    // 各线程写入自己的 shared memory 元素, tile = {1, 2, ..., 32}.
    tile[rank] = in[rank];
    // block.sync() 等待 group 内全部线程到达, 保证之前的 shared memory 写入对所有线程可见.
    block.sync();
    // T0 读取 T1 写入的 tile[1]=2, T30 读取 tile[31]=32, T31 通过 %32 回到 tile[0]=1.
    out[rank] = tile[(rank + 1) % block.size()];
}
int main() {
    int host[32]{}, *p = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    cooperative_block_kernel<<<1, 32>>>(device_in, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i + 1) % 32 + 1; });
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_in));
}
