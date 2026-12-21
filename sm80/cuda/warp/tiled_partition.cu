/* demo-meta
{
  "id": "sm80.cuda.warp.tiled_partition",
  "title": "Cooperative tile partition",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "warp",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cooperative_groups::tiled_partition"
  ],
  "variants": [],
  "knowledge_points": [
    "tiled_partition<8> maps successive groups of eight threads to independent tiles; shuffle broadcasts within a tile."
  ],
  "prerequisites": [
    "sm80.cuda.synchronization.cooperative_block",
    "sm80.cuda.warp.shfl_sync"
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
__global__ void tiled_partition_kernel(int* out) {
    // cg::tiled_partition<8>(parent): 把 32 线程的 block 划分为四个 8 线程的 tile.
    // Tile 0 = T0~T7, Tile 1 = T8~T15, Tile 2 = T16~T23, Tile 3 = T24~T31.
    // 每个 tile 中的 thread_rank() 都从 0 开始, 范围为 0~7.
    auto tile = cg::tiled_partition<8>(cg::this_thread_block());
    // tile.shfl(value, src_rank): 从当前 tile 中 rank=src_rank 的线程读取 value.
    // src_rank=0, 所以 T0~T7 读到 0, T8~T15 读到 8, T16~T23 读到 16, T24~T31 读到 24.
    out[threadIdx.x] = tile.shfl(int(threadIdx.x), 0);
}
int main() {
    int host[32]{}, *p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    tiled_partition_kernel<<<1, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i / 8 * 8; });
    CUDA_CHECK(cudaFree(p));
}
