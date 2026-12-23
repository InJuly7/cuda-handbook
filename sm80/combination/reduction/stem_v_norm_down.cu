/* demo-meta
{
  "id": "sm80.combination.reduction.stem_v_norm_down",
  "title": "STEM max-downsampled V norm",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "One warp computes L2 norm per row then reduces the maximum norm across a sample group."
  ],
  "prerequisites": [
    "sm80.combination.reduction.rmsnorm"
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

__global__ void stem_v_norm_down_kernel(const float* in, float* out) {
    int lane = threadIdx.x;
    float m = 0;
    for (int row = 0; row < 4; ++row) {
        float x = in[row * 32 + lane], ss = x * x;
        for (int d = 16; d; d /= 2) ss += __shfl_xor_sync(0xffffffff, ss, d);
        // 在采样行中不断更新最大的 L2 norm.
        m = fmaxf(m, sqrtf(ss));
    }
    out[lane] = m;
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_in[128];
    for (int i = 0; i < 128; ++i) host_in[i] = float((i % 32) % 4 + i / 32 + 1);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    stem_v_norm_down_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    float best = 0;
    for (int r = 0; r < 4; ++r) {
        float s = 0;
        for (int i = 0; i < 32; ++i) s += (i % 4 + r + 1) * (i % 4 + r + 1);
        best = std::fmax(best, std::sqrt(s));
    }
    verify::all_near(host, best, 1e-5f);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
