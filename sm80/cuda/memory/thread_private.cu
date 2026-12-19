/* demo-meta
{
  "id": "sm80.cuda.memory.thread_private",
  "title": "Automatic thread-private variables",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "automatic device variables"
  ],
  "variants": [],
  "knowledge_points": [
    "Local scalar and array values are private to each thread; the experiment does not require a specific physical placement."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    122,
    125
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

__global__ void thread_private_kernel(int* out) {
    int values[4];
    for (int j = 0; j < 4; ++j) values[j] = int(threadIdx.x) + j;
    out[threadIdx.x] = values[threadIdx.x % 4];
}
int main() {
    int host[32]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    thread_private_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + i % 4; });
    check(cudaFree(device));
}
