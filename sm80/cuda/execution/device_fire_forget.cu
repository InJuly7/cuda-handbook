/* demo-meta
{
  "id": "sm80.cuda.execution.device_fire_forget",
  "title": "Independent device child streams",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaStreamFireAndForget"
  ],
  "variants": [],
  "knowledge_points": [
    "CDP2 fire-and-forget child launches do not impose ordering on other work; distinct children therefore write disjoint ranges."
  ],
  "prerequisites": [
    "sm80.cuda.execution.device_launch"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/dynamic-parallelism.html"
  ],
  "pmpp_pdf_pages": [
    484,
    486,
    498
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

__global__ void device_fire_forget_child_kernel(int* p, int offset) { p[offset + threadIdx.x] = offset + threadIdx.x + 1; }
__global__ void device_fire_forget_parent_kernel(int* p) {
    if (threadIdx.x == 0) {
        device_fire_forget_child_kernel<<<1, 32, 0, cudaStreamFireAndForget>>>(p, 0);
        device_fire_forget_child_kernel<<<1, 32, 0, cudaStreamFireAndForget>>>(p, 32);
    }
}
int main() {
    int host[64]{}, *p = nullptr;
    check(cudaMalloc(&p, sizeof(host)));
    check(cudaMemset(p, 0, sizeof(host)));
    device_fire_forget_parent_kernel<<<1, 32>>>(p);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 1; });
    check(cudaFree(p));
}
