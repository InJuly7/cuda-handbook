/* demo-meta
{
  "id": "sm80.combination.matrix.paired_dot_product",
  "title": "Two projections sharing input registers",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A single input element updates two independent dot-product accumulators."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.fmaf_rn"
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

__global__ void paired_dot_product_kernel(float* out) {
    int i = threadIdx.x;
    float a = 0, b = 0;
    for (int k = 0; k < 8; ++k) {
        // 两个独立的点积累加器复用同一个输入元素.
        float x = i + k + 1;
        a = fmaf(x, float(k + 1), a);
        b = fmaf(x, float(8 - k), b);
    }
    out[2 * i] = a;
    out[2 * i + 1] = b;
}
int main() {
    float host[64]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    paired_dot_product_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        float s = 0;
        for (int k = 0; k < 8; ++k) s += (i / 2 + k + 1) * (i % 2 ? 8 - k : k + 1);
        return s;
    });

    CUDA_CHECK(cudaFree(device));
}
