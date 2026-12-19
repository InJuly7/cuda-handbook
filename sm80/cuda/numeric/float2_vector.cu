/* demo-meta
{
  "id": "sm80.cuda.numeric.float2_vector",
  "title": "Two-component CUDA vector",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "float2",
    "make_float2"
  ],
  "variants": [],
  "knowledge_points": [
    "make_float2 constructs a vector with independently accessible x and y components."
  ],
  "prerequisites": [
    "sm80.cuda.memory.vector_load"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    501,
    502,
    417,
    418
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

__global__ void float2_vector_kernel(float2* out) { out[threadIdx.x] = make_float2(float(threadIdx.x), float(2 * threadIdx.x + 1)); }
int main() {
    float2 host[32]{}, *p = nullptr;
    check(cudaMalloc(&p, sizeof(host)));
    float2_vector_kernel<<<1, 32>>>(p);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return host[i].x == i && host[i].y == 2 * i + 1; });
    check(cudaFree(p));
}
