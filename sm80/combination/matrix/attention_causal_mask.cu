/* demo-meta
{
  "id": "sm80.combination.matrix.attention_causal_mask",
  "title": "Causal attention mask",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Masked future positions contribute zero probability and valid prefix probabilities sum to one."
  ],
  "prerequisites": [
    "sm80.combination.reduction.stable_softmax"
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

__global__ void attention_causal_mask_kernel(const float* in, int query, float* out) {
    int key = threadIdx.x;
    // 将未来 key 的 score 设为负无穷, 使其 softmax 概率为 0.
    float score = key <= query ? in[key] : -INFINITY;
    float m = score;
    for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    float e = expf(score - m), s = e;
    for (int d = 16; d; d /= 2) s += __shfl_xor_sync(0xffffffff, s, d);
    out[key] = e / s;
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float(i) / 4;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    attention_causal_mask_kernel<<<1, 32>>>(device_in, 11, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    double s = 0;
    for (int i = 0; i <= 11; ++i) s += std::exp(i / 4.);
    verify::check_indices(32, [&](int i) { return i > 11 ? host[i] == 0 : std::abs(host[i] - std::exp(i / 4.) / s) < 1e-6; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
