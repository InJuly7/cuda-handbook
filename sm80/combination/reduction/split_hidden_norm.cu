/* demo-meta
{
  "id": "sm80.combination.reduction.split_hidden_norm",
  "title": "Merge split hidden-dimension norm",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "One projection split per warp produces a norm contribution; their sums normalize the entire vector."
  ],
  "prerequisites": [
    "sm80.combination.reduction.multiwarp_rmsnorm"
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

__global__ void split_hidden_norm_kernel(const float* in, float* out) {
    __shared__ float sum[2];
    int i = threadIdx.x;
    float x = in[i], s = x * x;
    for (int d = 16; d; d /= 2) s += __shfl_xor_sync(0xffffffff, s, d);
    // 每个 projection split 提供自己的平方和, 归一化时需要合并所有 split.
    if (i % 32 == 0) sum[i / 32] = s;
    __syncthreads();
    out[i] = x * rsqrtf((sum[0] + sum[1]) / 64 + 1e-5f);
}
int main() {
    float host[64]{}, *device = nullptr;
    float host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i + 1;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    split_hidden_norm_kernel<<<1, 64>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    float ss = 0;
    for (int i = 1; i <= 64; ++i) ss += i * i;
    verify::check_indices(64, [&](int i) { return std::abs(host[i] - (i + 1) / std::sqrt(ss / 64 + 1e-5f)) < 1e-5f; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
