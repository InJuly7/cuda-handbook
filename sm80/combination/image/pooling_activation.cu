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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void pooling_activation_kernel(const int* in, int* out) {
    int t = threadIdx.x;
    if (t >= 6) return;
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
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    pooling_activation_kernel<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int i) {
        int p = (i / 3) * 12 + 2 * (i % 3);
        int ref = (source[p] + source[p + 1] + source[p + 6] + source[p + 7]) / 4;
        return (ref > 0 ? ref : 0);
    });
    check(cudaFree(input));
    check(cudaFree(output));
}
