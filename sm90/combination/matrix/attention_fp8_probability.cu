/* demo-meta
{
  "id": "sm90.combination.matrix.attention_fp8_probability",
  "title": "Probability scaling before FP8 PV multiplication",
  "stage": "sm90",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_90",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Scale softmax weights into FP8 dynamic range, multiply by V, and apply the reciprocal scale after accumulation."
  ],
  "prerequisites": [
    "sm90.combination.matrix.attention_fp8_scales"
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
#include <cuda_fp8.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void attention_fp8_probability_kernel(float* out) {
    int i = threadIdx.x;
    float p = float(i % 4 + 1) / 128.f;
    // softmax 概率通常较小, 先乘 64 再转换为 E4M3, 提高有效表示范围.
    // 实际 q=FP8(p*64), PV 累加完成后除以 64 恢复概率的比例.
    float q = float(__nv_fp8_e4m3(p * 64));
    float v = float(i % 3 + 1);
    float sum = q * v;
    for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
    out[i] = sum / 64.f;
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    attention_fp8_probability_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    float v = 0;
    for (int i = 0; i < 32; ++i) v += (i % 4 + 1) * (i % 3 + 1) / 128.f;
    verify::all_equal(host, v);

    CUDA_CHECK(cudaFree(device));
}
