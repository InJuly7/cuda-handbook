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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ __launch_bounds__(32) void launch_bounds_kernel(int* out) { out[threadIdx.x] = threadIdx.x; }
int main() {
    cudaFuncAttributes attr{};
    check(cudaFuncGetAttributes(&attr, launch_bounds_kernel));
    verify::require(attr.maxThreadsPerBlock == 32);
}
