/* demo-meta
{
  "id": "sm80.combination.sorting.radix_refine_boundary",
  "title": "Refine top-K boundary with 11-11-10 radix passes",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Three descending-key histogram passes keep the candidates sharing the selected prefix and resolve a rank to an exact FP32 bit pattern."
  ],
  "prerequisites": [
    "sm80.combination.sorting.histogram_rank_threshold",
    "sm80.combination.sorting.ordered_float_key"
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

__global__ void radix_refine_boundary_kernel(const float* in, float* out) {
    __shared__ int hist[2048];
    __shared__ unsigned prefix;
    __shared__ int remaining;
    int lane = threadIdx.x;
    float x = in[lane];
    unsigned key = ~__float_as_uint(x) & 0x7fffffffu;
    if (lane == 0) {
        prefix = 0;
        remaining = 7;
    }
    __syncwarp();
    unsigned mask = 0;
    const int shifts[] = {21, 10, 0};
    for (int pass = 0; pass < 3; ++pass) {
        int shift = shifts[pass], bins = pass == 2 ? 1024 : 2048;
        for (int b = lane; b < bins; b += 32) hist[b] = 0;
        __syncwarp();
        // 只统计具有前几轮选定前缀的 key.
        if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & (bins - 1)], 1);
        __syncwarp();
        if (lane == 0) {
            int rank = remaining;
            int b = 0;
            for (; b < bins; ++b) {
                if (rank < hist[b]) break;
                rank -= hist[b];
            }
            // 将选中的 bin 扩展到阈值前缀中, 并保留目标在该 bin 内的 rank.
            prefix |= unsigned(b) << shift;
            remaining = rank;
        }
        __syncwarp();
        mask |= unsigned(bins - 1) << shift;
    }
    if (lane == 0) out[0] = __uint_as_float(~prefix & 0x7fffffffu);
}
int main() {
    float host[1]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = 1.0f + float((i * 11) % 32) * .00001f;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    radix_refine_boundary_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::require(host[0] == 1.f + 24 * .00001f);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
