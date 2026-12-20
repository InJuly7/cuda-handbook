/* demo-meta
{
  "id": "sm80.cuda.execution.grid_dim",
  "title": "Grid dimensions",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "gridDim"
  ],
  "variants": [],
  "knowledge_points": [
    "gridDim.x is the number of blocks in the launch."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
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

// gridDim.x 是 x 维的 block 数量, blockDim.x 是每个 block 的 x 维线程数量.
__global__ void grid_dim_kernel(int* out) { out[blockIdx.x * blockDim.x + threadIdx.x] = gridDim.x; }

int main() {
    int* device = nullptr;
    int host[64]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    grid_dim_kernel<<<2, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 2);
    CUDA_CHECK(cudaFree(device));
}
