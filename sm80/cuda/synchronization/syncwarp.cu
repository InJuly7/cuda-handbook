/* demo-meta
{
  "id": "sm80.cuda.synchronization.syncwarp",
  "title": "Warp synchronization",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__syncwarp"
  ],
  "variants": [],
  "knowledge_points": [
    "__syncwarp orders shared memory writes among participating lanes."
  ],
  "prerequisites": [
    "sm80.cuda.memory.shared_memory",
    "sm80.cuda.execution.warp_size"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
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


__global__ void demo(int* out) {
    __shared__ int s[32];
    s[threadIdx.x] = threadIdx.x;
    __syncwarp(0xffffffff);
    out[threadIdx.x] = s[threadIdx.x ^ 1];
}

int main() {
    int* device = nullptr;
    int host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i) {
        assert(host[i] == (i ^ 1));
    }
    check(cudaFree(device));
}
