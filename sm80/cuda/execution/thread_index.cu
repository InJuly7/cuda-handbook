/* demo-meta
{
  "id": "sm80.cuda.execution.thread_index",
  "title": "Thread and block indices",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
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
    "threadIdx.x identifies a thread within its block; blockIdx.x and blockDim.x form the global index."
  ],
  "prerequisites": [],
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

// 每个 block 的 threadIdx.x 从 0 开始, 加上 blockIdx.x * blockDim.x 得到全局索引.
__global__ void thread_index_kernel(int* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = i + 1;
}

int main() {
    int* device = nullptr;
    int host[64]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    thread_index_kernel<<<2, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 1; });
    CUDA_CHECK(cudaFree(device));
}
