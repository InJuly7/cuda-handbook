/* demo-meta
{
  "id": "sm80.cuda.memory.restrict_pointer",
  "title": "Restrict-qualified pointers",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__restrict__"
  ],
  "variants": [],
  "knowledge_points": [
    "Independent input and output allocations meet the no-alias contract; kernel results agree with an ordinary reference."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memcpy"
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

// restrict 修饰的指针承诺相关访问不会发生别名重叠, 便于编译器独立优化 load 和 store.
__global__ void restrict_pointer_kernel(const int* __restrict__ input, int* __restrict__ output) {
    int i = threadIdx.x;
    output[i] = input[i] + 1;
}
int main() {
    int src[32], dst[32]{}, *a = nullptr, *b = nullptr;
    for (int i = 0; i < 32; ++i) src[i] = i;
    CUDA_CHECK(cudaMalloc(&a, sizeof(src)));
    CUDA_CHECK(cudaMalloc(&b, sizeof(dst)));
    CUDA_CHECK(cudaMemcpy(a, src, sizeof(src), cudaMemcpyHostToDevice));
    restrict_pointer_kernel<<<1, 32>>>(a, b);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(dst, b, sizeof(dst), cudaMemcpyDeviceToHost));
    verify::generated(dst, [&](int i) { return src[i] + 1; });
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
}
