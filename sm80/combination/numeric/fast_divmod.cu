/* demo-meta
{
  "id": "sm80.combination.numeric.fast_divmod",
  "title": "Fast constant division and modulo",
  "stage": "sm80",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Multiply-high with a precomputed reciprocal maps a linear work index to quotient and remainder."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.umulhi"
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

__global__ void fast_divmod_kernel(const unsigned* in, unsigned* out) {
    unsigned i = in[threadIdx.x];
    // 乘以 3 的定点倒数, 取乘积的高 32 位再右移一次得到商.
    unsigned q = __umulhi(i, 0xaaaaaaabu) >> 1;
    out[2 * threadIdx.x] = q;
    out[2 * threadIdx.x + 1] = i - 3 * q;
}
int main() {
    unsigned host[64]{}, *device = nullptr;
    unsigned host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i * 231u + 7;
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fast_divmod_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        unsigned x = (i / 2) * 231 + 7;
        return i % 2 ? x % 3 : x / 3;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
