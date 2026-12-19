/* demo-meta
{
  "id": "sm80.combination.image.convolution_gradients",
  "title": "Convolution input and filter gradients",
  "stage": "sm80",
  "kind": "combination",
  "topic": "image",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each output derivative scatters contributions to both input and filter gradients; atomics accumulate overlapping windows."
  ],
  "prerequisites": [
    "sm80.combination.image.convolution_direct",
    "sm80.cuda.memory.atomic_add"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    383,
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

__global__ void convolution_gradients_kernel(const int* in, int* out) {
    int i = threadIdx.x;
    if (i >= 5) return;
    int grad = in[10 + i];
    for (int k = 0; k < 3; ++k) {
        atomicAdd(out + i + k, grad * in[7 + k]);
        atomicAdd(out + 7 + k, grad * in[i + k]);
    }
}
int main() {
    int source[15]{}, result[10]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 15; ++i) source[i] = i % 7 - 2;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    convolution_gradients_kernel<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, 7, [&](int x) {
        int ref = 0;
        for (int i = 0; i < 5; ++i)
            for (int k = 0; k < 3; ++k)
                if (i + k == x) ref += source[10 + i] * source[7 + k];
        return ref;
    });
    verify::generated(result + 7, 3, [&](int k) {
        int ref = 0;
        for (int i = 0; i < 5; ++i) ref += source[10 + i] * source[i + k];
        return ref;
    });
    check(cudaFree(input));
    check(cudaFree(output));
}
