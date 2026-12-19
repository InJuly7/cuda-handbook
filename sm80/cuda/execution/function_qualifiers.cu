/* demo-meta
{
  "id": "sm80.cuda.execution.function_qualifiers",
  "title": "Host/device/kernel function qualifiers",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__host__",
    "__device__",
    "__global__"
  ],
  "variants": [],
  "knowledge_points": [
    "A host-device function returns the same value on both sides; a global function executes on device and invokes a device function."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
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
__host__ __device__ int twice(int val) { return 2 * val; }
__device__ int next(int val) { return val + 1; }
__global__ void function_qualifiers_kernel(int* output) { output[threadIdx.x] = next(twice(threadIdx.x)); }
int main() {
    int host[32]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    function_qualifiers_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return twice(i) + 1; });
    check(cudaFree(device));
}
