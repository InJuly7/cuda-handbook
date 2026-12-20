/* demo-meta
{
  "id": "sm80.combination.matrix.stem_sample_group_sum",
  "title": "STEM strided sample-group reduction",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Token rows separated by a stride are summed with individual scales; K groups are stored in reverse order."
  ],
  "prerequisites": [
    "sm80.combination.matrix.blockwise_scaled_gemm"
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

__global__ void stem_sample_group_sum_kernel(float* out) {
    int i = threadIdx.x, g = i / 8, col = i % 8;
    float sum = 0;
    // 按采样步长遍历具有相同余数的行, 对各行加权求和.
    for (int r = g; r < 16; r += 4) sum += (r + col + 1) * (.5f * (r % 2 + 1));
    // 将 K 的采样组按逆序写入输出.
    out[(3 - g) * 8 + col] = sum;
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    stem_sample_group_sum_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        float v = 0;
        for (int r = 3 - i / 8; r < 16; r += 4) v += (r + i % 8 + 1) * (.5f * (r % 2 + 1));
        return v;
    });

    CUDA_CHECK(cudaFree(device));
}
