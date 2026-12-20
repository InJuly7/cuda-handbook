/* demo-meta
{
  "id": "sm80.combination.image.pooling_activation",
  "title": "Pooling and activation",
  "stage": "sm80",
  "kind": "combination",
  "topic": "image",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Nonoverlapping 2x2 average pooling followed by a pointwise ReLU maps each region to a single output."
  ],
  "prerequisites": [
    "sm80.combination.image.image_blur"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    377,
    385
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void pooling_activation_kernel(const int* in, int* out) {
    int t = threadIdx.x;
    if (t >= 6) return;
    // 两个维度的步长均为 2, 每个输出对应互不重叠的 2x2 pooling 窗口.
    int x = 2 * (t % 3), y = 2 * (t / 3), sum = 0;
    for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) sum += in[(y + dy) * 6 + x + dx];
    int average = sum / 4;
    out[t] = average > 0 ? average : 0;
}
int main() {
    int source[24]{}, result[6]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 24; ++i) source[i] = i - 11;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    pooling_activation_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int i) {
        int p = (i / 3) * 12 + 2 * (i % 3);
        int ref = (source[p] + source[p + 1] + source[p + 6] + source[p + 7]) / 4;
        return (ref > 0 ? ref : 0);
    });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
