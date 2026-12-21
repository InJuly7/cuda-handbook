/* demo-meta
{
  "id": "sm80.cuda.memory.thread_private",
  "title": "Automatic thread-private variables",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "automatic device variables"
  ],
  "variants": [],
  "knowledge_points": [
    "Local scalar and array values are private to each thread; the experiment does not require a specific physical placement."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    122,
    125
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

__global__ void thread_private_kernel(int* out) {
    // values 是每个线程独有的局部变量(自动存储期), 编译器可以将其放在寄存器或 local memory 中.
    int values[4];
    // T0: values = {0, 1, 2, 3}, T1: values = {1, 2, 3, 4}.
    for (int j = 0; j < 4; ++j) values[j] = int(threadIdx.x) + j;
    // T0 写入 out[0] = values[0] = 0, T1 写入 out[1] = values[1] = 2.
    out[threadIdx.x] = values[threadIdx.x % 4];
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    thread_private_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + i % 4; });
    CUDA_CHECK(cudaFree(device));
}
