/* demo-meta
{
  "id": "sm80.cuda.execution.device_recursion",
  "title": "Recursive device function",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__noinline__",
    "device recursion"
  ],
  "variants": [],
  "knowledge_points": [
    "A bounded recursive device call computes a triangular number for each lane."
  ],
  "prerequisites": [
    "sm80.cuda.execution.function_qualifiers"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    511
  ]
}
*/

#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__device__ __noinline__ int sum_to(int n) {
    return n == 0 ? 0 : n + sum_to(n - 1);
}

__global__ void demo(int* out) {
    out[threadIdx.x] = sum_to(int(threadIdx.x));
}
int main() {
    int host[32]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i)
        assert(host[i] == i * (i + 1) / 2);
    check(cudaFree(device));
}
