/* demo-meta
{
  "id": "sm80.cuda.memory.atomic_exch",
  "title": "atomicExch",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "atomicExch"
  ],
  "variants": [],
  "knowledge_points": [
    "Atomic exchange stores a new value."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memset",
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

// atomicExch 将指定地址的值替换为 9, 并返回旧值.
__global__ void atomic_exch_kernel(int* out) { atomicExch(out, 9); }

int main() {
    int* device = nullptr;
    int host[1]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    atomic_exch_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 9);
    CUDA_CHECK(cudaFree(device));
}
