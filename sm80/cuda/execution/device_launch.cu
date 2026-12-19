/* demo-meta
{
  "id": "sm80.cuda.execution.device_launch",
  "title": "Device-side kernel launch",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "device-side kernel launch"
  ],
  "variants": [],
  "knowledge_points": [
    "A parent thread launches a child grid with data-dependent dimensions. Host synchronization waits for the complete hierarchy."
  ],
  "prerequisites": [
    "sm80.cuda.execution.function_qualifiers",
    "sm80.cuda.execution.dim3"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/dynamic-parallelism.html"
  ],
  "pmpp_pdf_pages": [
    484,
    489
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

__global__ void device_launch_child_kernel(int* out, int value) { out[threadIdx.x] = value + threadIdx.x; }
__global__ void device_launch_parent_kernel(int* out, int n) {
    if (threadIdx.x == 0) device_launch_child_kernel<<<1, n>>>(out, 7);
}
int main() {
    int host[32]{}, *p = nullptr;
    check(cudaMalloc(&p, sizeof(host)));
    device_launch_parent_kernel<<<1, 32>>>(p, 32);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return 7 + i; });
    check(cudaFree(p));
}
