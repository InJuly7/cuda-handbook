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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

struct Base {
    __device__ virtual int apply(int) = 0;
};
struct Add : Base {
    __device__ int apply(int x) override { return x + 3; }
};
struct Multiply : Base {
    __device__ int apply(int x) override { return 2 * x; }
};
// 通过 Base* 调用虚函数, 根据 device 上构造的实际对象类型分派到对应实现.
__device__ __noinline__ int invoke(Base* fun, int x) { return fun->apply(x); }

__global__ void device_virtual_kernel(int* out) {
    Add a;
    Multiply b;
    Base* fun = threadIdx.x % 2 ? static_cast<Base*>(&a) : static_cast<Base*>(&b);
    out[threadIdx.x] = invoke(fun, threadIdx.x);
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    device_virtual_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i % 2 ? i + 3 : i * 2); });
    CUDA_CHECK(cudaFree(device));
}
