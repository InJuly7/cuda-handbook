/* demo-meta
{
  "id": "sm80.cuda.execution.warp_size",
  "title": "Warp size",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "warpSize"
  ],
  "variants": [],
  "knowledge_points": [
    "warpSize reports the number of lanes in one warp."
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
    out[threadIdx.x] = warpSize;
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
        assert(host[i] == 32);
    }
    check(cudaFree(device));
}
