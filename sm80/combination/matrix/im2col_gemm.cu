/* demo-meta
{
  "id": "sm80.combination.matrix.im2col_gemm",
  "title": "Convolution lowering to GEMM",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Input patches are expanded into columns indexed by channel and filter coordinates; matrix multiplication reproduces direct convolution."
  ],
  "prerequisites": [
    "sm80.combination.image.cnn_forward",
    "sm80.combination.matrix.matmul_naive"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    390,
    395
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

__global__ void im2col_gemm_lower_kernel(const int* input, int* columns) {
    int i = blockIdx.x * 32 + threadIdx.x;
    if (i >= 216) return;
    // 将空间位置展开为列, 将 (channel, filter y, filter x) 展开为 patch 矩阵的行.
    int p = i % 18, k = i / 18, n = p / 9, y = p % 9 / 3, x = p % 3;
    int c = k / 6, ky = k % 6 / 3, kx = k % 3;
    columns[i] = input[((n * 2 + c) * 4 + y + ky) * 5 + x + kx];
}
__global__ void im2col_gemm_gemm_kernel(const int* input, const int* columns, int* out) {
    int i = blockIdx.x * 32 + threadIdx.x;
    if (i >= 36) return;
    int n = i / 18, m = i % 18 / 9, p = i % 9 + n * 9, sum = 0;
    // filter 的一行与 patch 的对应列做点积, 得到一个卷积输出.
    for (int k = 0; k < 12; ++k) sum += input[80 + m * 12 + k] * columns[k * 18 + p];
    out[i] = sum;
}
int main() {
    int source[104], result[36], *input = nullptr, *columns = nullptr, *out = nullptr;
    for (int i = 0; i < 80; ++i) source[i] = i % 9 - 4;
    for (int i = 80; i < 104; ++i) source[i] = i % 5 - 2;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&columns, 216 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&out, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    im2col_gemm_lower_kernel<<<7, 32>>>(input, columns);
    CUDA_CHECK(cudaGetLastError());
    im2col_gemm_gemm_kernel<<<2, 32>>>(input, columns, out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, out, sizeof(result), cudaMemcpyDeviceToHost));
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
    CUDA_CHECK(cudaFree(columns));
    CUDA_CHECK(cudaFree(out));
}
