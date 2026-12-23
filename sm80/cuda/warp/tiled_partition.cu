/* demo-meta
{
  "id": "sm80.cuda.warp.tiled_partition",
  "title": "Cooperative tile partition",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "warp",
  "target": "sm_80",
  "learned": true,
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
__global__ void tiled_partition_kernel(const int* in, int* out) {
    // cg::tiled_partition<8>(parent): 把 64 线程的 block 划分为 8 个 tile, 每个 warp 包含 4 个 tile.
    //
    // Warp 0  [ T0~ T7] [ T8~T15] [T16~T23] [T24~T31]
    //           Tile 0    Tile 1    Tile 2    Tile 3
    //
    // Warp 1  [T32~T39] [T40~T47] [T48~T55] [T56~T63]
    //           Tile 4    Tile 5    Tile 6    Tile 7
    //
    // 每个 tile 中的 thread_rank() 都从 0 开始, 范围为 0~7.
    auto tile = cg::tiled_partition<8>(cg::this_thread_block());
    // tile.shfl(value, src_rank): 从当前 tile 中 src_rank 的线程读取 value.
    // src_rank=0, 所以 Tile 0~7 中的线程分别读到 0, 8, 16, 24, 32, 40, 48, 56.
    out[threadIdx.x] = tile.shfl(in[threadIdx.x], 0);
}
int main() {
    int host[64]{}, *p = nullptr;
    int host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    tiled_partition_kernel<<<1, 64>>>(device_in, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i / 8 * 8; });
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_in));
}
