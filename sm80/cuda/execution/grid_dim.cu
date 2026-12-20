/* demo-meta
{
  "id": "sm80.cuda.execution.grid_dim",
  "title": "Grid and block dimensions",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "gridDim",
    "blockDim"
  ],
  "variants": [
    "gridDim.x",
    "blockDim.x"
  ],
  "knowledge_points": [
    "gridDim.x is the number of blocks along x; blockDim.x is the number of threads along x in each block."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#thread-hierarchy"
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

struct Dimensions {
    unsigned int grid_dim;
    unsigned int block_dim;
};

// gridDim.x 是 x 维的 block 数量, blockDim.x 是每个 block 中 x 维的线程数量.
__global__ void grid_dim_kernel(Dimensions* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = {gridDim.x, blockDim.x};
}

int main() {
    Dimensions* device = nullptr;
    Dimensions host[64]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    grid_dim_kernel<<<2, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    // <<<2, 32>>> 启动的所有线程看到相同的 gridDim.x 和 blockDim.x.
    verify::all_of(host, [](const Dimensions& dims) { return dims.grid_dim == 2 && dims.block_dim == 32; });
    CUDA_CHECK(cudaFree(device));
}
