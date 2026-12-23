/* demo-meta
{
  "id": "sm80.cuda.numeric.popc",
  "title": "Population count",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__popc"
  ],
  "variants": [],
  "knowledge_points": [
    "Population count returns the number of set bits; the mask derived from the lane contains exactly lane low bits."
  ],
  "prerequisites": [
    "sm80.cuda.warp.ballot_sync"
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

__global__ void popc_kernel(const unsigned* in, int* out) {
    // 1u << threadIdx.x 将单个 1 左移, 减 1 后形成低 threadIdx.x 位为 1 的 mask.
    unsigned mask = in[threadIdx.x];
    // __popc(mask): 统计 32 位整数中值为 1 的 bit 数量.
    // T0: mask=0x00000000, 返回 0. T1: mask=0x00000001, 返回 1.
    // T4: mask=0x0000000f, 返回 4. T31: mask=0x7fffffff, 返回 31.
    out[threadIdx.x] = __popc(mask);
}
int main() {
    int host[32]{}, *device = nullptr;
    unsigned host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = (1u << i) - 1u;
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    popc_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
