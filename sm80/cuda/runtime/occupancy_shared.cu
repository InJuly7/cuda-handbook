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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void occupancy_shared_kernel(int* out) {
    extern __shared__ int work[];
    work[threadIdx.x] = threadIdx.x;
    __syncthreads();
    out[threadIdx.x] = work[threadIdx.x ^ 1];
}
int main() {
    int base = 0, more = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&base, occupancy_shared_kernel, 32, 32 * sizeof(int)));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&more, occupancy_shared_kernel, 32, 16 * 1024));
    verify::require(base >= more && more > 0);
    int host[32]{}, *p = nullptr;
    check(cudaMalloc(&p, sizeof(host)));
    occupancy_shared_kernel<<<1, 32, 16 * 1024>>>(p);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i ^ 1); });
    check(cudaFree(p));
}
