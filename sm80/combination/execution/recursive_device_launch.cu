/* demo-meta
{
  "id": "sm80.combination.execution.recursive_device_launch",
  "title": "Recursive device work decomposition",
  "stage": "sm80",
  "kind": "combination",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A device kernel recursively divides an uneven interval until each child can fill its small disjoint output range."
  ],
  "prerequisites": [
    "sm80.cuda.execution.device_launch",
    "sm80.cuda.runtime.pending_launch_limit"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/dynamic-parallelism.html"
  ],
  "pmpp_pdf_pages": [
    487,
    495
  ],
  "rdc": true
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

__global__ void recursive_device_launch_kernel(int* out, int start, int count) {
    if (threadIdx.x != 0) return;
    if (count <= 4) {
        for (int i = start; i < start + count; ++i) out[i] = i + 7;
    } else {
        int left = count / 2;
        recursive_device_launch_kernel<<<1, 1>>>(out, start, left);
        recursive_device_launch_kernel<<<1, 1>>>(out, start + left, count - left);
    }
}
int main() {
    int host[37]{}, *p = nullptr;
    check(cudaMalloc(&p, sizeof(host)));
    check(cudaMemset(p, 0, sizeof(host)));
    recursive_device_launch_kernel<<<1, 1>>>(p, 0, 37);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 7; });
    check(cudaFree(p));
}
