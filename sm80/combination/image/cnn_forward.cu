/* demo-meta
{
  "id": "sm80.combination.image.cnn_forward",
  "title": "Batched multichannel convolution",
  "stage": "sm80",
  "kind": "combination",
  "topic": "image",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Grid coordinates cover output pixels, channels and batches; each thread accumulates over input channels and filter positions."
  ],
  "prerequisites": [
    "sm80.combination.image.convolution_direct",
    "sm80.cuda.execution.dim3"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    386,
    389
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

__global__ void cnn_forward_kernel(const int* in, int* out) {
    int x = threadIdx.x, y = threadIdx.y, m = blockIdx.y, n = blockIdx.z;
    if (x >= 3 || y >= 3) return;
    int sum = 0;
    // 一个输出元素需要遍历所有输入通道和 filter 空间坐标并累加.
    for (int c = 0; c < 2; ++c)
        for (int ky = 0; ky < 2; ++ky)
            for (int kx = 0; kx < 3; ++kx) sum += in[((n * 2 + c) * 4 + y + ky) * 5 + x + kx] * in[80 + (((m * 2 + c) * 2 + ky) * 3 + kx)];
    out[((n * 2 + m) * 3 + y) * 3 + x] = sum;
}
int main() {
    int source[104]{}, result[36]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 80; ++i) source[i] = i % 9 - 4;
    for (int i = 80; i < 104; ++i) source[i] = i % 5 - 2;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    cnn_forward_kernel<<<dim3(1, 2, 2), dim3(4, 8)>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int i) {
        int n = i / 18, m = (i / 9) % 2, y = (i / 3) % 3, x = i % 3;
        int ref = 0;
        for (int c = 0; c < 2; ++c)
            for (int ky = 0; ky < 2; ++ky)
                for (int kx = 0; kx < 3; ++kx)
                    ref += source[((n * 2 + c) * 4 + y + ky) * 5 + x + kx] * source[80 + (((m * 2 + c) * 2 + ky) * 3 + kx)];
        return ref;
    });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
