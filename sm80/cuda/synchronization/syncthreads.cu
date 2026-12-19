/* demo-meta
{
  "id": "sm80.cuda.synchronization.syncthreads",
  "title": "Block synchronization",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__syncthreads"
  ],
  "variants": [],
  "knowledge_points": [
    "All block threads reach the barrier before reading other threads' shared-memory writes."
  ],
  "prerequisites": [
    "sm80.cuda.memory.shared_memory"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "warp_reason": "Two warps exchange shared data."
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

__global__ void syncthreads_kernel(int* out) {
    __shared__ int s[64];
    s[threadIdx.x] = threadIdx.x;
    __syncthreads();
    out[threadIdx.x] = s[(threadIdx.x + 32) % 64];
}

int main() {
    int* device = nullptr;
    int host[64]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    syncthreads_kernel<<<1, 64>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i + 32) % 64; });
    check(cudaFree(device));
}
