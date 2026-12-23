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

__global__ void paired_dot_product_kernel(const float* in, const float* w0, const float* w1, float* out) {
    int i = threadIdx.x;
    float a = 0, b = 0;
    for (int k = 0; k < 8; ++k) {
        // 两个独立的点积累加器复用同一个输入元素.
        float x = in[i * 8 + k];
        a = fmaf(x, w0[k], a);
        b = fmaf(x, w1[k], b);
    }
    out[2 * i] = a;
    out[2 * i + 1] = b;
}
int main() {
    float host[64]{}, *device = nullptr;
    float host_in[256];
    for (int i = 0; i < 256; ++i) host_in[i] = i / 8 + i % 8 + 1;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    float host_w0[8];
    for (int i = 0; i < 8; ++i) host_w0[i] = i + 1;
    float* device_w0 = nullptr;
    CUDA_CHECK(cudaMalloc(&device_w0, sizeof(host_w0)));
    CUDA_CHECK(cudaMemcpy(device_w0, host_w0, sizeof(host_w0), cudaMemcpyHostToDevice));
    float host_w1[8];
    for (int i = 0; i < 8; ++i) host_w1[i] = 8 - i;
    float* device_w1 = nullptr;
    CUDA_CHECK(cudaMalloc(&device_w1, sizeof(host_w1)));
    CUDA_CHECK(cudaMemcpy(device_w1, host_w1, sizeof(host_w1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    paired_dot_product_kernel<<<1, 32>>>(device_in, device_w0, device_w1, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        float s = 0;
        for (int k = 0; k < 8; ++k) s += (i / 2 + k + 1) * (i % 2 ? 8 - k : k + 1);
        return s;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
    CUDA_CHECK(cudaFree(device_w0));
    CUDA_CHECK(cudaFree(device_w1));
}
