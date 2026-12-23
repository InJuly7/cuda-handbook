/* demo-meta
{
  "id": "sm80.cuda.numeric.ffs",
  "title": "__ffs",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__ffs"
  ],
  "variants": [],
  "knowledge_points": [
    "First-set-bit is one-based and returns zero for an empty mask."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.popc"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// __ffs 返回最低有效置位 bit 的位置, 从 1 开始编号, 输入为 0 时返回 0.
// T0 输入 0, T1 输入 1, ..., T31 输入 1u<<30; 验证位置按 1-based 编号.
// __ffs(int x) 查找最低置位位置, 与返回置位总数的 __popc 用途不同.
__global__ void ffs_kernel(const unsigned* in, int* out) { out[threadIdx.x] = __ffs(in[threadIdx.x]); }
int main() {
    int host[32]{}, *device = nullptr;
    unsigned host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i ? (1u << (i - 1)) : 0u;
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    ffs_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
