/* demo-meta
{
  "id": "sm80.combination.reduction.multiwarp_rmsnorm",
  "title": "Multi-warp RMS normalization",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Warp reductions spill only a sum per warp to shared memory before normalization."
  ],
  "prerequisites": [
    "sm80.combination.reduction.rmsnorm",
    "sm80.combination.reduction.block_reduction"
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

__global__ void multiwarp_rmsnorm_kernel(const float* in, float* out) {
    __shared__ float partial[4];
    int t = threadIdx.x;
    float x = in[t], s = x * x;
    // 一个 block 有 128 个线程 (4 个 warp), 每个线程持有一个 x=t%13-6, 先计算自己的平方 s=x*x.
    // __shfl_xor_sync(mask,s,d) 从同 warp 中编号为 lane^d 的 lane 取 s, d=16,8,4,2,1.
    // 每轮把两组平方和合并, 5 轮后 warp 的全部 32 个 lane 都得到该 warp 的平方和.
    for (int d = 16; d; d /= 2) s += __shfl_xor_sync(0xffffffff, s, d);
    // 每个 warp 的 lane 0 将平方和写入 shared partial, 避免同一位置重复写入.
    // warp:         0      1      2       3
    // threadIdx:   0..31  32..63 64..95  96..127
    // partial:      455    419    490     395
    if (t % 32 == 0) partial[t / 32] = s;
    // 等待 4 个 warp 都写完 partial, 每个线程再累加这 4 项, 得到全 block 的平方和 s=1759.
    __syncthreads();
    s = 0;
    for (int i = 0; i < 4; ++i) s += partial[i];
    // RMSNorm: 均方根 RMS=sqrt(sum(x*x)/N+eps), 输出为 x/RMS, eps=1e-5 防止全零时除零.
    // N=128, rsqrtf 返回平方根倒数, 因此用乘法完成归一化. 例如 T0 输出约 -1.61854.
    out[t] = x * rsqrtf(s / 128 + 1e-5f);
}
int main() {
    float host[128]{}, *device = nullptr;
    float host_in[128];
    for (int i = 0; i < 128; ++i) host_in[i] = float(i % 13 - 6);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    multiwarp_rmsnorm_kernel<<<1, 128>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    float s = 0;
    for (int i = 0; i < 128; ++i) {
        float x = float(i % 13 - 6);
        s += x * x;
    }
    verify::check_indices(128, [&](int i) { return std::abs(host[i] - (i % 13 - 6) / std::sqrt(s / 128 + 1e-5f)) < 1e-5f; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
