/* demo-meta
{
  "id": "sm80.cuda.warp.shfl_up_sync",
  "title": "shfl up sync",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "warp",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__shfl_up_sync"
  ],
  "variants": [],
  "knowledge_points": [
    "Up shuffle reads an earlier lane; the boundary lane retains its own value."
  ],
  "prerequisites": [
    "sm80.cuda.warp.active_mask"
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

__global__ void shfl_up_sync_kernel(int* out) { out[threadIdx.x] = __shfl_up_sync(0xffffffff, int(threadIdx.x), 1); }

int main() {
    int* device = nullptr;
    int host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    shfl_up_sync_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i == 0 ? 0 : i - 1); });
    check(cudaFree(device));
}
