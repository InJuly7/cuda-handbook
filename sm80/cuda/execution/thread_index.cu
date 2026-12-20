/* demo-meta
{
  "id": "sm80.cuda.execution.thread_index",
  "title": "Thread and block indices",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "threadIdx",
    "blockIdx",
    "blockDim"
  ],
  "variants": [
    "threadIdx.x",
    "blockIdx.x",
    "blockDim.x"
  ],
  "knowledge_points": [
    "threadIdx.x ranges from 0 to blockDim.x - 1; blockIdx.x ranges from 0 to gridDim.x - 1.",
    "blockIdx.x * blockDim.x + threadIdx.x gives the global index in a 1D launch."
  ],
  "prerequisites": [],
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

struct ThreadIndices {
    unsigned int thread_idx;
    unsigned int block_idx;
};

// threadIdx.x 的范围为 [0, blockDim.x - 1], 在每个 block 中重新从 0 开始.
// blockIdx.x 的范围为 [0, gridDim.x - 1], 同一个 block 中的所有线程取值相同.
// 一维启动时, 全局索引 i 的范围为 [0, gridDim.x * blockDim.x - 1].
__global__ void thread_index_kernel(ThreadIndices* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = {threadIdx.x, blockIdx.x};
}

int main() {
    ThreadIndices* device = nullptr;
    ThreadIndices host[64]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0xff, sizeof(host)));

    thread_index_kernel<<<2, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    // threadIdx.x 为 0~31, 每个 block 重复一次; blockIdx.x 为 0~1.
    verify::check_indices(64, [&](int i) { return host[i].thread_idx == i % 32 && host[i].block_idx == i / 32; });
    CUDA_CHECK(cudaFree(device));
}
