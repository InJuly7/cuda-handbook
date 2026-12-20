/* demo-meta
{
  "id": "sm80.cuda.runtime.occupancy",
  "title": "Active blocks per multiprocessor",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cudaOccupancyMaxActiveBlocksPerMultiprocessor"
  ],
  "variants": [],
  "knowledge_points": [
    "Occupancy API reports a positive bound for a valid block size."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.function_attributes"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void occupancy_kernel(int* p) { p[threadIdx.x] = threadIdx.x; }

int main() {
    int blocks = 0, device = 0, limit = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    // 根据 kernel, block 大小及 dynamic shared memory 字节数查询每个 SM 的最大常驻 block 数.
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, occupancy_kernel, 32, 0));
    // cudaDevAttrMaxBlocksPerMultiprocessor 是 GPU 硬件允许每个 SM 同时常驻的最大 block 数, 与具体 kernel 无关.
    CUDA_CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxBlocksPerMultiprocessor, device));
    // kernel 的常驻 block 数受寄存器, shared memory 等资源限制, 因此不能超过硬件上限.
    verify::require(blocks > 0 && blocks <= limit);
}
