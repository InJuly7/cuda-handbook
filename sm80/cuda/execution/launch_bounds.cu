/* demo-meta
{
  "id": "sm80.cuda.execution.launch_bounds",
  "title": "Kernel launch bounds",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__launch_bounds__"
  ],
  "variants": [],
  "knowledge_points": [
    "A kernel annotated with a 32-thread maximum reports that launch limit."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.function_attributes"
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

// __launch_bounds__ 的第一个参数声明该 kernel 每个 block 支持的最大线程数.
__global__ __launch_bounds__(32) void launch_bounds_kernel(int* out) { out[threadIdx.x] = threadIdx.x; }
int main() {
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, launch_bounds_kernel));
    verify::require(attr.maxThreadsPerBlock == 32);
}
