/* demo-meta
{
  "id": "sm80.combination.warp.warp_reduce",
  "title": "Warp shuffle reduction",
  "stage": "sm80",
  "kind": "combination",
  "topic": "warp",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "XOR shuffle tree sums one value from each lane; all 32 lanes receive the same sum."
  ],
  "prerequisites": [
    "sm80.cuda.warp.shfl_xor_sync"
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

__global__ void warp_reduce_kernel(int* out) {
    int value = threadIdx.x + 1;
    for (int mask = 16; mask > 0; mask /= 2) value += __shfl_xor_sync(0xffffffff, value, mask);
    out[threadIdx.x] = value;
}
int main() {
    int *device = nullptr, host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    warp_reduce_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 528);
    check(cudaFree(device));
}
