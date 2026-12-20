/* demo-meta
{
  "id": "sm80.combination.image.grayscale",
  "title": "Independent pixel conversion",
  "stage": "sm80",
  "kind": "combination",
  "topic": "image",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Channels are combined independently per pixel; two-dimensional indexing maps each valid pixel once."
  ],
  "prerequisites": [
    "sm80.cuda.execution.dim3",
    "sm80.combination.execution.predicated_tail"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    47,
    49,
    74,
    80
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

__global__ void grayscale_kernel(const int* in, int* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 7 && y < 5) {
        // 将像素坐标展开为线性索引, 混合该像素交错存储的三个颜色通道.
        int pixel = y * 7 + x;
        out[pixel] = (in[3 * pixel] + 2 * in[3 * pixel + 1] + in[3 * pixel + 2]) / 4;
    }
}
int main() {
    int source[105]{}, result[35]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 105; ++i) source[i] = i % 23;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    grayscale_kernel<<<dim3(2, 1), dim3(4, 8)>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int i) { return (source[3 * i] + 2 * source[3 * i + 1] + source[3 * i + 2]) / 4; });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
