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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__global__ void tiled_partition_kernel(int* out) {
    auto tile = cg::tiled_partition<8>(cg::this_thread_block());
    out[threadIdx.x] = tile.shfl(int(threadIdx.x), 0);
}
int main() {
    int host[32]{}, *p = nullptr;
    check(cudaMalloc(&p, sizeof(host)));
    tiled_partition_kernel<<<1, 32>>>(p);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i / 8 * 8; });
    check(cudaFree(p));
}
