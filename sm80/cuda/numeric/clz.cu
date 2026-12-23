/* demo-meta
{
  "id": "sm80.cuda.numeric.clz",
  "title": "Count leading zero bits",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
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

__global__ void clz_kernel(const unsigned* in, int* out) {
    // __clz(x): 从 32 位整数最高位起统计连续的 0, 遇到第一个 1 即停止, x=0 时返回 32.
    // 1u << threadIdx.x 将唯一的 1 移到 bit threadIdx.x, 前面的 0 有 31-threadIdx.x 个.
    // T0: 0x00000001 -> 31. T1: 0x00000002 -> 30. T31: 0x80000000 -> 0.
    out[threadIdx.x] = __clz(in[threadIdx.x]);
}
int main() {
    int host[32]{}, *device = nullptr;
    unsigned host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = 1u << i;
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    clz_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return 31 - i; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
