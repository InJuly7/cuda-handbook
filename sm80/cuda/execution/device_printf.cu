/* demo-meta
{
  "id": "sm80.cuda.execution.device_printf",
  "title": "Device printf",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "device printf"
  ],
  "variants": [],
  "knowledge_points": [
    "A device thread emits a diagnostic; device synchronization flushes output and the return value counts processed arguments."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.device_synchronize"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    511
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
    if (threadIdx.x == 0)
        out[0] = printf("lane=%d\n", int(threadIdx.x));
}
int main() {
    int host[1]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 1; ++i)
        assert(host[i] == 1);
    check(cudaFree(device));
}
