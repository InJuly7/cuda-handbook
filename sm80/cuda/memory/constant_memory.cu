/* demo-meta
{
  "id": "sm80.cuda.memory.constant_memory",
  "title": "Constant memory",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__constant__",
    "cudaGetSymbolSize"
  ],
  "variants": [
    "cudaMemcpyToSymbol"
  ],
  "knowledge_points": [
    "A host symbol copy initializes a read-only device constant array; lanes may read the same or different positions."
  ],
  "prerequisites": [
    "sm80.cuda.memory.device_symbol"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    124,
    125,
    178,
    180,
    415,
    416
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

// constant memory 在 device 端为只读, host 通过 symbol copy 初始化 weights.
__constant__ int weights[4];
// 所有 lane 同时读取 weights[0] 时, constant cache 可以广播同一地址的数据.
__global__ void constant_memory_kernel(int* out) { out[threadIdx.x] = weights[0] + weights[threadIdx.x % 4]; }
int main() {
    int values[4] = {3, 7, 11, 19}, host[32]{}, *p = nullptr;
    CUDA_CHECK(cudaMemcpyToSymbol(weights, values, sizeof(values)));
    size_t bytes = 0;
    CUDA_CHECK(cudaGetSymbolSize(&bytes, weights));
    verify::require(bytes == sizeof(values));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    constant_memory_kernel<<<1, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return values[0] + values[i % 4]; });
    CUDA_CHECK(cudaFree(p));
}
