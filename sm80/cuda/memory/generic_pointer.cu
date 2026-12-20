/* demo-meta
{
  "id": "sm80.cuda.memory.generic_pointer",
  "title": "Generic device address space",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__isShared",
    "__isGlobal"
  ],
  "variants": [],
  "knowledge_points": [
    "The same device function consumes either global or shared pointers; address-space predicates identify the originating memory."
  ],
  "prerequisites": [
    "sm80.cuda.memory.shared_memory",
    "sm80.cuda.execution.device_recursion"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    515,
    516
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

// generic pointer 可以指向不同 device 地址空间, 此函数同时接收 shared 和 global 指针.
__device__ __noinline__ int read_value(const int* p) { return *p; }
__global__ void generic_pointer_kernel(int* out) {
    __shared__ int tile[32];
    int t = threadIdx.x;
    tile[t] = t + 1;
    out[t] = t + 2;
    int a = read_value(tile + t), b = read_value(out + t);
    out[t] = __isShared(tile + t) && __isGlobal(out + t) && a == t + 1 && b == t + 2;
}
int main() {
    int host[32]{}, *p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    generic_pointer_kernel<<<1, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(p));
}
