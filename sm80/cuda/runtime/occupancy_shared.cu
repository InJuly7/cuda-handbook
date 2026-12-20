/* demo-meta
{
  "id": "sm80.cuda.runtime.occupancy_shared",
  "title": "Shared-memory occupancy limits",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "dynamic shared memory occupancy"
  ],
  "variants": [],
  "knowledge_points": [
    "Querying occupancy with different dynamic shared-memory requirements shows that allocating more shared memory cannot increase the residency bound for the same kernel and block size."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.occupancy",
    "sm80.cuda.memory.dynamic_shared",
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    138,
    140,
    164,
    165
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

__global__ void occupancy_shared_kernel(int* out) {
    extern __shared__ int work[];
    work[threadIdx.x] = threadIdx.x;
    __syncthreads();
    out[threadIdx.x] = work[threadIdx.x ^ 1];
}
int main() {
    int base = 0, more = 0;
    // 保持 block 大小不变, 比较不同 dynamic shared memory 用量对常驻 block 数的影响.
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&base, occupancy_shared_kernel, 32, 32 * sizeof(int)));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&more, occupancy_shared_kernel, 32, 16 * 1024));
    verify::require(base >= more && more > 0);
    int host[32]{}, *p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    occupancy_shared_kernel<<<1, 32, 16 * 1024>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i ^ 1); });
    CUDA_CHECK(cudaFree(p));
}
