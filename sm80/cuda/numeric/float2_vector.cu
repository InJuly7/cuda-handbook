/* demo-meta
{
  "id": "sm80.cuda.numeric.float2_vector",
  "title": "Two-component CUDA vector",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// make_float2 构造两个分量的向量, 通过 x 和 y 访问各分量.
// float2 由两个 FP32 分量组成, 大小为 8 字节且要求 8 字节对齐; make_float2(x, y) 负责构造.
__global__ void float2_vector_kernel(float2* out) { out[threadIdx.x] = make_float2(float(threadIdx.x), float(2 * threadIdx.x + 1)); }
int main() {
    float2 host[32]{}, *p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    float2_vector_kernel<<<1, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return host[i].x == i && host[i].y == 2 * i + 1; });
    CUDA_CHECK(cudaFree(p));
}
