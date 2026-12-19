/* demo-meta
{
  "id": "sm80.cuda.numeric.bfloat16_conversion",
  "title": "bfloat16 conversion",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__float2bfloat16",
    "__bfloat162float"
  ],
  "variants": [],
  "knowledge_points": [
    "An exactly representable value survives BF16 conversion."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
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
#include <cuda_bf16.h>

__global__ void bfloat16_conversion_kernel(float* out) { out[threadIdx.x] = __bfloat162float(__float2bfloat16(1.5f)); }

int main() {
    float* device = nullptr;
    float host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    bfloat16_conversion_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1.5f);
    check(cudaFree(device));
}
