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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void convolution_gradients_kernel(const int* in, int* out) {
    int i = threadIdx.x;
    if (i >= 5) return;
    int grad = in[10 + i];
    // 一个输出梯度分别向 dInput 累加 grad * weight, 向 dWeight 累加 grad * input.
    for (int k = 0; k < 3; ++k) {
        atomicAdd(out + i + k, grad * in[7 + k]);
        atomicAdd(out + 7 + k, grad * in[i + k]);
    }
}
int main() {
    int source[15]{}, result[10]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 15; ++i) source[i] = i % 7 - 2;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    convolution_gradients_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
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
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
