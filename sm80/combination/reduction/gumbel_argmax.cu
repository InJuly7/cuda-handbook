/* demo-meta
{
  "id": "sm80.combination.reduction.gumbel_argmax",
  "title": "Gumbel-max token selection",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Add a deterministic Gumbel perturbation to each logit and reduce the winning score and token index stably."
  ],
  "prerequisites": [
    "sm80.combination.numeric.gumbel_noise",
    "sm80.combination.warp.warp_reduce"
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

__global__ void gumbel_argmax_kernel(const float* in, int* out) {
    int lane = threadIdx.x;
    float score = in[lane] - logf(fmaxf(-logf(in[32 + lane]), 1e-20f));
    int idx = lane;
    for (int d = 16; d; d /= 2) {
        float v = __shfl_xor_sync(0xffffffff, score, d);
        int j = __shfl_xor_sync(0xffffffff, idx, d);
        // 同时传递扰动后的 logit 和对应索引, 分数相同时选择更小的索引.
        if (v > score || (v == score && j < idx)) {
            score = v;
            idx = j;
        }
    }
    out[lane] = idx;
}
int main() {
    int host[32]{}, *device = nullptr;
    float host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i < 32 ? float(i % 5) : float(i - 32 + 1) / 32;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    gumbel_argmax_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    int best = 0;
    float m = -INFINITY;
    for (int i = 0; i < 32; ++i) {
        float s = float(i % 5) - std::log(std::fmax(-std::log(float(i + 1) / 32), 1e-20f));
        if (s > m) {
            m = s;
            best = i;
        }
    }
    verify::all_equal(host, best);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
