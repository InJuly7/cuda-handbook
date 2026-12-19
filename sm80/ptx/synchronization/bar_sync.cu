/* demo-meta
{
  "id": "sm80.ptx.synchronization.bar_sync",
  "title": "Named CTA barrier",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "bar.sync"
  ],
  "variants": [],
  "knowledge_points": [
    "bar.sync waits for its specified participating threads and orders their shared writes."
  ],
  "prerequisites": [
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ],
  "warp_reason": "Two warps participate in one named barrier."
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

__global__ void bar_sync_kernel(int* out) {
    __shared__ int data[64];
    data[threadIdx.x] = threadIdx.x;
    asm volatile("bar.sync 1, 64;" ::: "memory");
    out[threadIdx.x] = data[(threadIdx.x + 32) % 64];
}

int main() {
    int* device = nullptr;
    int host[64]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    bar_sync_kernel<<<1, 64>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i + 32) % 64; });
    check(cudaFree(device));
}
