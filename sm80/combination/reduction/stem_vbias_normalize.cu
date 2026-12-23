/* demo-meta
{
  "id": "sm80.combination.reduction.stem_vbias_normalize",
  "title": "STEM value-norm bias normalization",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Log norm values are globally standardized, rectified, scaled and averaged over local blocks."
  ],
  "prerequisites": [
    "sm80.combination.reduction.stem_v_norm_down",
    "sm80.combination.warp.subwarp_reduce"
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

__global__ void stem_vbias_normalize_kernel(const float* in, float* out) {
    int i = threadIdx.x;
    float v = logf(in[i]), sum = v;
    for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
    float mean = sum / 32;
    float sq = (v - mean) * (v - mean);
    for (int d = 16; d; d /= 2) sq += __shfl_xor_sync(0xffffffff, sq, d);
    // 使用行均值和方差标准化每个 log norm, 再将负值截断为 0.
    float z = fmaxf(0.f, (v - mean) * rsqrtf(sq / 32 + 1e-6f));
    // 对连续四个 lane 的截断结果求平均值.
    for (int d = 1; d <= 2; d *= 2) z += __shfl_xor_sync(0xffffffff, z, d);
    out[i] = z / 4;
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float(i + 1);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    stem_vbias_normalize_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    float m = 0, s = 0;
    for (int i = 1; i <= 32; ++i) m += std::log(float(i));
    m /= 32;
    for (int i = 1; i <= 32; ++i) {
        float x = std::log(float(i)) - m;
        s += x * x;
    }
    verify::check_indices(32, [&](int i) {
        float a = 0;
        for (int j = i / 4 * 4; j < i / 4 * 4 + 4; ++j) a += std::fmax(0.f, (std::log(float(j + 1)) - m) / std::sqrt(s / 32 + 1e-6f));
        return std::abs(host[i] - a / 4) < 1e-5f;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
