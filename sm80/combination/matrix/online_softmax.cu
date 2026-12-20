/* demo-meta
{
  "id": "sm80.combination.matrix.online_softmax",
  "title": "Online softmax with weighted values",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Streaming tiles update the running max, denominator, and numerator by rescaling old state before adding new terms."
  ],
  "prerequisites": [
    "sm80.combination.reduction.softmax_merge_stats"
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

__global__ void online_softmax_kernel(float* out) {
    int lane = threadIdx.x;
    float m = -INFINITY, s = 0, y = 0;
    for (int tile = 0; tile < 2; ++tile) {
        float score = float(lane + tile * 17) / 8;
        float v = float(lane % 5 + tile);
        float tm = score;
        for (int d = 16; d; d /= 2) tm = fmaxf(tm, __shfl_xor_sync(0xffffffff, tm, d));
        // 更新运行最大值, 以这个最大值为基准计算当前 tile 的权重.
        float nm = fmaxf(m, tm), w = expf(score - nm), ts = w, ty = w * v;
        for (int d = 16; d; d /= 2) {
            ts += __shfl_xor_sync(0xffffffff, ts, d);
            ty += __shfl_xor_sync(0xffffffff, ty, d);
        }
        // 旧分子和分母先按新的最大值重新缩放, 再累加当前 tile 的贡献.
        float old = expf(m - nm);
        s = s * old + ts;
        y = y * old + ty;
        m = nm;
    }
    out[lane] = y / s;
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    online_softmax_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    double s = 0, y = 0;
    for (int t = 0; t < 2; ++t)
        for (int i = 0; i < 32; ++i) {
            double w = std::exp((i + t * 17) / 8.);
            s += w;
            y += w * (i % 5 + t);
        }
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - y / s) < 1e-5; });

    CUDA_CHECK(cudaFree(device));
}
