/* demo-meta
{
  "id": "sm80.cuda.runtime.memcpy",
  "title": "Host and device copies",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaMemcpy"
  ],
  "variants": [
    "cudaMemcpyHostToDevice",
    "cudaMemcpyDeviceToHost"
  ],
  "knowledge_points": [
    "cudaMemcpy transfers bytes in both directions, preserving values."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.malloc"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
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

int main() {
    int source[4] = {3, 5, 7, 9}, result[4]{};
    int* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(source)));
    // 拷贝大小按字节计算, direction 参数指定源和目标的内存空间.
    CUDA_CHECK(cudaMemcpy(p, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(result, p, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, source);
    CUDA_CHECK(cudaFree(p));
}
