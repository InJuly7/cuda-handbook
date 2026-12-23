/* demo-meta
{
  "id": "sm80.combination.numeric.rope_neox",
  "title": "NeoX rotary position embedding",
  "stage": "sm80",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Pairs from opposite halves of a head rotate by the same position-dependent sine and cosine."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.cosf",
    "sm80.cuda.numeric.sinf"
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

__global__ void rope_neox_kernel(const float* in, float* out) {
    int i = threadIdx.x;
    float x = in[i], y = in[32 + i];
    float a = .05f * i, c = cosf(a), s = sinf(a);
    // 从 head 的前半部分和后半部分取一对分量, 使用相同的 sin 和 cos 进行旋转.
    out[i] = x * c - y * s;
    out[i + 32] = y * c + x * s;
}
int main() {
    float host[64]{}, *device = nullptr;
    float host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i < 32 ? i + 1 : 2 * (i - 32) + 3;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    rope_neox_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        float x = i + 1, y = 2 * i + 3, a = .05f * i, c = std::cos(a), s = std::sin(a);
        return std::abs(host[i] - (x * c - y * s)) < 1e-5f && std::abs(host[i + 32] - (y * c + x * s)) < 1e-5f;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
