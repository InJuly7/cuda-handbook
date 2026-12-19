/* demo-meta
{
  "id": "sm80.cuda.execution.grid_dim",
  "title": "Grid dimensions",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "gridDim"
  ],
  "variants": [],
  "knowledge_points": [
    "gridDim.x is the number of blocks in the launch."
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
    out[blockIdx.x * blockDim.x + threadIdx.x] = gridDim.x;
}

int main() {
    int* device = nullptr;
    int host[64]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    demo<<<2, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 64; ++i) {
        assert(host[i] == 2);
    }
    check(cudaFree(device));
}
