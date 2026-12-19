/* demo-meta
{
  "id": "sm80.cuda.execution.device_virtual",
  "title": "Device virtual dispatch",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "device virtual function"
  ],
  "variants": [],
  "knowledge_points": [
    "Virtual dispatch is performed on objects constructed on device; one call site selects different derived implementations."
  ],
  "prerequisites": [
    "sm80.cuda.execution.device_recursion",
    "sm80.cuda.execution.device_new_delete"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    511,
    516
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

struct Base {
    __device__ virtual int apply(int) = 0;
};
struct Add : Base {
    __device__ int apply(int x) override { return x + 3; }
};
struct Multiply : Base {
    __device__ int apply(int x) override { return 2 * x; }
};
__device__ __noinline__ int invoke(Base* fun, int x) { return fun->apply(x); }

__global__ void device_virtual_kernel(int* out) {
    Add a;
    Multiply b;
    Base* fun = threadIdx.x % 2 ? static_cast<Base*>(&a) : static_cast<Base*>(&b);
    out[threadIdx.x] = invoke(fun, threadIdx.x);
}
int main() {
    int host[32]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    device_virtual_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i % 2 ? i + 3 : i * 2); });
    check(cudaFree(device));
}
