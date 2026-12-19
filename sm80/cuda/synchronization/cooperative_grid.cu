/* demo-meta
{
  "id": "sm80.cuda.synchronization.cooperative_grid",
  "title": "Cooperative grid synchronization",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaLaunchCooperativeKernel",
    "cooperative_groups::this_grid",
    "grid_group::sync"
  ],
  "variants": [],
  "knowledge_points": [
    "A cooperatively launched grid supports synchronization across blocks, which permits safe read-after-write between block outputs."
  ],
  "prerequisites": [
    "sm80.cuda.synchronization.cooperative_block",
    "sm80.cuda.runtime.occupancy"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    362,
    513
  ],
  "warp_reason": "Two resident blocks exchange global data at a grid barrier."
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
__global__ void cooperative_grid_kernel(int* out) {
    auto grid = cg::this_grid();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = i + 1;
    grid.sync();
    out[64 + i] = out[(i + 32) % 64];
}
int main() {
    int supported = 0, dev = 0, max_blocks = 0;
    check(cudaGetDevice(&dev));
    check(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, dev));
    verify::require(supported);
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, cooperative_grid_kernel, 32, 0));
    verify::require(max_blocks >= 2);
    int host[128]{}, *p = nullptr;
    check(cudaMalloc(&p, sizeof(host)));
    void* args[] = {&p};
    check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(cooperative_grid_kernel), dim3(2), dim3(32), args, 0, nullptr));
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, 64, [](int i) { return i + 1; });
    verify::generated(host + 64, 64, [](int i) { return (i + 32) % 64 + 1; });
    check(cudaFree(p));
}
