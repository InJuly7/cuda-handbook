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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
__global__ void restrict_pointer_kernel(const int* __restrict__ input, int* __restrict__ output) {
    int i = threadIdx.x;
    output[i] = input[i] + 1;
}
int main() {
    int src[32], dst[32]{}, *a = nullptr, *b = nullptr;
    for (int i = 0; i < 32; ++i) src[i] = i;
    check(cudaMalloc(&a, sizeof(src)));
    check(cudaMalloc(&b, sizeof(dst)));
    check(cudaMemcpy(a, src, sizeof(src), cudaMemcpyHostToDevice));
    restrict_pointer_kernel<<<1, 32>>>(a, b);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(dst, b, sizeof(dst), cudaMemcpyDeviceToHost));
    verify::generated(dst, [&](int i) { return src[i] + 1; });
    check(cudaFree(a));
    check(cudaFree(b));
}
