/* demo-meta
{
  "id": "sm80.combination.image.convolution_constant",
  "title": "convolution constant",
  "stage": "sm80",
  "kind": "combination",
  "topic": "image",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "One constant filter is shared by all lanes while each lane accumulates an independent window."
  ],
  "prerequisites": [
    "sm80.combination.image.convolution_direct",
    "sm80.cuda.memory.constant_memory",
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    178,
    181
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

__constant__ int filter[3];
__global__ void convolution_constant_kernel(const int* in, int* out) {
    int i = blockIdx.x * 32 + threadIdx.x;
    if (i >= 37) return;
    int sum = 0;
    // 每个线程使用同一组 constant memory filter 系数, 独立累加自己的窗口.
    for (int k = -1; k <= 1; ++k)
        if (i + k >= 0 && i + k < 37) sum += filter[k + 1] * in[i + k];
    out[i] = sum;
}
int main() {
    int source[37]{}, result[37]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 37; ++i) source[i] = i % 11 - 5;
    const int weights[3] = {2, -1, 3};
    CUDA_CHECK(cudaMemcpyToSymbol(filter, weights, sizeof(weights)));
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    convolution_constant_kernel<<<2, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    const int filter[3] = {2, -1, 3};
    verify::generated(result, [&](int i) {
        int ref = 0;
        for (int k = -1; k <= 1; ++k)
            if (i + k >= 0 && i + k < 37) ref += filter[k + 1] * source[i + k];
        return ref;
    });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
