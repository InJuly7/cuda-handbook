/* demo-meta
{
  "id": "sm80.cuda.numeric.clz",
  "title": "Count leading zero bits",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__clz"
  ],
  "variants": [],
  "knowledge_points": [
    "A single set bit in position lane has 31-lane leading zero bits."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.popc"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ],
  "pmpp_pdf_pages": [
    493,
    495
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
    out[threadIdx.x] = __clz(1u << threadIdx.x);
}
int main() {
    int host[32]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i)
        assert(host[i] == 31 - i);
    check(cudaFree(device));
}
