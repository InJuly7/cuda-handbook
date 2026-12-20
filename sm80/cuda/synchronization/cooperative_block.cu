/* demo-meta
{
  "id": "sm80.cuda.synchronization.cooperative_block",
  "title": "Cooperative thread block",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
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
// this_thread_block() 表示当前 block 的全体线程, sync() 对它们的内存访问建立顺序.
__global__ void cooperative_block_kernel(int* out) {
    __shared__ int tile[32];
    auto block = cg::this_thread_block();
    unsigned rank = block.thread_rank();
    tile[rank] = rank + 1;
    block.sync();
    out[rank] = tile[(rank + 1) % block.size()];
}
int main() {
    int host[32]{}, *p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    cooperative_block_kernel<<<1, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i + 1) % 32 + 1; });
    CUDA_CHECK(cudaFree(p));
}
