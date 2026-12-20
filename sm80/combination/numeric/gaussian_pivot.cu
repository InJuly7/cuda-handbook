/* demo-meta
{
  "id": "sm80.combination.numeric.gaussian_pivot",
  "title": "Shared Gaussian elimination with partial pivoting",
  "stage": "sm80",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A lane selects and swaps the largest-magnitude pivot row; remaining lanes eliminate their rows between block-wide barriers."
  ],
  "prerequisites": [
    "sm80.combination.reduction.block_reduction",
    "sm80.cuda.numeric.double_precision"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    535,
    538
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void gaussian_pivot_kernel(const double* in, double* out) {
    __shared__ double a[3][4];
    int r = threadIdx.x;
    if (r < 3)
        for (int c = 0; c < 4; ++c) a[r][c] = in[r * 4 + c];
    __syncthreads();
    for (int k = 0; k < 3; ++k) {
        if (r == 0) {
            // 在剩余行中选择绝对值最大的 pivot, 交换到当前行并归一化.
            int pivot = k;
            for (int j = k + 1; j < 3; ++j)
                if (fabs(a[j][k]) > fabs(a[pivot][k])) pivot = j;
            assert(fabs(a[pivot][k]) > 1e-12);
            for (int c = 0; c < 4; ++c) {
                double tmp = a[k][c];
                a[k][c] = a[pivot][c];
                a[pivot][c] = tmp;
            }
            double d = a[k][k];
            for (int c = k; c < 4; ++c) a[k][c] /= d;
        }
        __syncthreads();
        if (r < 3 && r != k) {
            // 保持归一化后的 pivot 行不变, 消去其他行的 pivot 列.
            double f = a[r][k];
            for (int c = k; c < 4; ++c) a[r][c] -= f * a[k][c];
        }
        __syncthreads();
    }
    if (r < 3) out[r] = a[r][3];
}
int main() {
    double source[12]{}, result[3]{};
    double *input = nullptr, *output = nullptr;
    double v[12] = {0, 2, 1, 1, 4, -1, 2, 17, 1, 3, 1, 2};
    for (int i = 0; i < 12; ++i) source[i] = v[i];
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    gaussian_pivot_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::check_indices(3, [&](int r) {
        double v = 0;
        for (int c = 0; c < 3; ++c) v += source[r * 4 + c] * result[c];
        return std::abs(v - source[r * 4 + 3]) < 1e-10;
    });
    verify::require(std::isfinite(result[0]) && std::isfinite(result[1]) && std::isfinite(result[2]));
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
