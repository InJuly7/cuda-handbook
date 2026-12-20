/* demo-meta
{
  "id": "sm80.cuda.memory.cvta_generic_to_shared",
  "title": "Shared address conversion",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__cvta_generic_to_shared"
  ],
  "variants": [],
  "knowledge_points": [
    "Converting two adjacent shared addresses produces byte offsets four bytes apart."
  ],
  "prerequisites": [
    "sm80.cuda.memory.shared_memory"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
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

__global__ void cvta_generic_to_shared_kernel(int* out) {
    __shared__ int s[32];
    // cvta = Convert Address (地址转换), 对应 PTX 的 cvta.to.shared 指令.
    // 将 generic pointer 转换为 shared memory 的字节地址, 用于 PTX 的 shared 地址操作数.
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(s));
    unsigned b = static_cast<unsigned>(__cvta_generic_to_shared(s + threadIdx.x));
    // a 和 b 都是整型字节地址, b - a 得到字节差 threadIdx.x * sizeof(int).
    // C++ 的 int* 指针相减 (s + threadIdx.x) - s 得到元素数 threadIdx.x.
    out[threadIdx.x] = b - a;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    cvta_generic_to_shared_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i * 4; });
    CUDA_CHECK(cudaFree(device));
}
