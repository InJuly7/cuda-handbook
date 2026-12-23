/* demo-meta
{
  "id": "sm80.cuda.execution.device_virtual",
  "title": "Device virtual dispatch",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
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
// Base::apply 声明为 virtual, 因此通过 Base* 调用 apply 时, 由实际指向的派生类对象重载实现.
// 指向 Add 时计算 x+3, 指向 Multiply 时计算 2*x, 使用同一个 invoke 函数即可调用两种实现.
__device__ __noinline__ int invoke(Base* fun, int x) { return fun->apply(x); }

__global__ void device_virtual_kernel(const int* in, int* out) {
    Add a;
    Multiply b;
    // threadIdx.x % 2 为 0 时选 b (Multiply), 为 1 时选 a (Add).
    // lane:    T0       T1     T2       T3     ...
    // fun:     &b       &a     &b       &a     ...
    // apply:   2*0=0    1+3=4  2*2=4    3+3=6  ...
    // CUDA device 虚函数调用必须使用在 device 上构造的对象, 这里 a,b 都在 kernel 内构造.
    Base* fun = threadIdx.x % 2 ? static_cast<Base*>(&a) : static_cast<Base*>(&b);
    out[threadIdx.x] = invoke(fun, in[threadIdx.x]);
}
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    device_virtual_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i % 2 ? i + 3 : i * 2); });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
