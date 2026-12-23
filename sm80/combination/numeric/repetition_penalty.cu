/* demo-meta
{
  "id": "sm80.combination.numeric.repetition_penalty",
  "title": "Sign-sensitive repetition penalty",
  "stage": "sm80",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A bit-mask selects logits; positive repeated logits are divided while negative repeated logits are multiplied before temperature scaling."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_or"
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

__global__ void repetition_penalty_kernel(const float* in, unsigned mask, float* out) {
    int i = threadIdx.x;
    float v = in[i];
    // 通过降低重复 token 的 logit 施加惩罚: 正值除以惩罚系数, 负值乘以惩罚系数.
    if ((mask >> i) & 1) v = v > 0 ? v * .5f : v * 2;
    out[i] = v * .25f;
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float(i - 16);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    repetition_penalty_kernel<<<1, 32>>>(device_in, 0xa5a5a5a5u, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        float x = float(i - 16);
        if ((0xa5a5a5a5u >> i) & 1) x = x > 0 ? x / 2 : x * 2;
        return x / 4;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
