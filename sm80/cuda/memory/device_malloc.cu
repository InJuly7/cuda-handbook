/* demo-meta
{
  "id": "sm80.cuda.memory.device_malloc",
  "title": "Device heap allocation",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "device malloc",
    "device free"
  ],
  "variants": [],
  "knowledge_points": [
    "Device malloc/free allocate and release per-thread storage; each lane preserves its own initialized values."
  ],
  "prerequisites": [
    "sm80.cuda.memory.thread_private",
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

__global__ void device_malloc_kernel(int* out) {
    int* p = static_cast<int*>(malloc(4 * sizeof(int)));
    if (p == nullptr) {
        out[threadIdx.x] = -1;
        return;
    }
    for (int i = 0; i < 4; ++i) p[i] = threadIdx.x + i;
    out[threadIdx.x] = p[threadIdx.x % 4];
    free(p);
}
int main() {
    int host[32]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    device_malloc_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + i % 4; });
    check(cudaFree(device));
}
