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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void thread_index_kernel(int* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = i + 1;
}

int main() {
    int* device = nullptr;
    int host[64]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    thread_index_kernel<<<2, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 1; });
    check(cudaFree(device));
}
