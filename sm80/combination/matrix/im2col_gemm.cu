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
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void lower(const int* input, int* columns) {
    int i = blockIdx.x * 32 + threadIdx.x;
    if (i >= 216)
        return;
    int p = i % 18, k = i / 18, n = p / 9, y = p % 9 / 3, x = p % 3;
    int c = k / 6, ky = k % 6 / 3, kx = k % 3;
    columns[i] = input[((n * 2 + c) * 4 + y + ky) * 5 + x + kx];
}
__global__ void gemm(const int* input, const int* columns, int* out) {
    int i = blockIdx.x * 32 + threadIdx.x;
    if (i >= 36)
        return;
    int n = i / 18, m = i % 18 / 9, p = i % 9 + n * 9, sum = 0;
    for (int k = 0; k < 12; ++k)
        sum += input[80 + m * 12 + k] * columns[k * 18 + p];
    out[i] = sum;
}
int main() {
    int source[104], result[36], *input = nullptr, *columns = nullptr, *out = nullptr;
    for (int i = 0; i < 80; ++i)
        source[i] = i % 9 - 4;
    for (int i = 80; i < 104; ++i)
        source[i] = i % 5 - 2;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&columns, 216 * sizeof(int)));
    check(cudaMalloc(&out, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    lower<<<7, 32>>>(input, columns);
    check(cudaGetLastError());
    gemm<<<2, 32>>>(input, columns, out);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, out, sizeof(result), cudaMemcpyDeviceToHost));
    for (int n = 0; n < 2; ++n)
        for (int m = 0; m < 2; ++m)
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 3; ++x) {
                    int ref = 0;
                    for (int c = 0; c < 2; ++c)
                        for (int ky = 0; ky < 2; ++ky)
                            for (int kx = 0; kx < 3; ++kx)
                                ref += source[((n * 2 + c) * 4 + y + ky) * 5 + x + kx] *
                                       source[80 + (((m * 2 + c) * 2 + ky) * 3 + kx)];
                    assert(result[((n * 2 + m) * 3 + y) * 3 + x] == ref);
                }
    check(cudaFree(input));
    check(cudaFree(columns));
    check(cudaFree(out));
}
