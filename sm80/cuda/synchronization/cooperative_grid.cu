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
__global__ void cooperative_grid_kernel(int* out) {
    auto grid = cg::this_grid();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = i + 1;
    grid.sync();
    out[64 + i] = out[(i + 32) % 64];
}
int main() {
    int supported = 0, dev = 0, max_blocks = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, dev));
    verify::require(supported);
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, cooperative_grid_kernel, 32, 0));
    verify::require(max_blocks >= 2);
    int host[128]{}, *p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    void* args[] = {&p};
    // Cooperative launch 支持 grid 范围的同步, 要求参与的所有 block 能够同时驻留.
    CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(cooperative_grid_kernel), dim3(2), dim3(32), args, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, 64, [](int i) { return i + 1; });
    verify::generated(host + 64, 64, [](int i) { return (i + 32) % 64 + 1; });
    CUDA_CHECK(cudaFree(p));
}
