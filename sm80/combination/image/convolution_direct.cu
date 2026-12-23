/* demo-meta
{
  "id": "sm80.combination.image.convolution_direct",
  "title": "Direct convolution with zero padding",
  "stage": "sm80",
  "kind": "combination",
  "topic": "image",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each output applies a filter to its neighbors; out-of-range samples contribute zero."
  ],
  "prerequisites": [
    "sm80.combination.image.image_blur",
    "sm80.cuda.memory.thread_private"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    171,
    177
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

__global__ void convolution_direct_kernel(const int* in, const int* filter, int* out) {
    int i = blockIdx.x * 32 + threadIdx.x;
    if (i >= 37) return;
    int sum = 0;
    // 半径为 1 的 filter 沿输入滑动, 超出输入范围的位置按 0 处理.
    for (int k = -1; k <= 1; ++k)
        if (i + k >= 0 && i + k < 37) sum += filter[k + 1] * in[i + k];
    out[i] = sum;
}
int main() {
    int source[37]{}, result[37]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 37; ++i) source[i] = i % 11 - 5;
    const int filter[3] = {2, -1, 3};
    int* device_filter = nullptr;
    CUDA_CHECK(cudaMalloc(&device_filter, sizeof(filter)));
    CUDA_CHECK(cudaMemcpy(device_filter, filter, sizeof(filter), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    convolution_direct_kernel<<<2, 32>>>(input, device_filter, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int i) {
        int ref = 0;
        for (int k = -1; k <= 1; ++k)
            if (i + k >= 0 && i + k < 37) ref += filter[k + 1] * source[i + k];
        return ref;
    });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
    CUDA_CHECK(cudaFree(device_filter));
}
