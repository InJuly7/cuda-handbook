/* demo-meta
{
  "id": "sm80.combination.matrix.matmul_naive",
  "title": "One thread per matrix output",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Row-major offset arithmetic maps a thread to one dot product; non-square shapes are checked."
  ],
  "prerequisites": [
    "sm80.cuda.execution.dim3",
    "sm80.combination.execution.predicated_tail"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    85,
    89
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

__global__ void matmul_naive_kernel(const int* in, int* out) {
    // C=A*B, A 为 5x9, B 为 9x7, C 为 5x7, 均按 row-major 存储.
    // r 和 c 分别是线程负责的矩阵 C 行列坐标. 两个 4x8 block 覆盖 8 列和 8 行.
    int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
    // C 的有效范围为 r<5 且 c<7, 越界线程直接返回.
    if (r >= 5 || c >= 7) return;
    int sum = 0;
    // in[0~44] 存 A, in[45~107] 存 B. k 遍历共同维度 0~8.
    // 每轮读取 A[r,k]=in[r*9+k] 和 B[k,c]=in[45+k*7+c], 乘积累加到 sum.
    // block(0,0) 的 thread(0,0) 负责 C[0,0]:
    // A[0,:] = {-6,1,-5,2,-4,3,-3,4,-2}, B[:,0] = {-3,-6,4,1,-2,-5,5,2,-1}.
    // sum=18-6-20+2+8-15-15+8+2=-18.
    for (int k = 0; k < 9; ++k) sum += in[r * 9 + k] * in[45 + k * 7 + c];
    // 写入 C[r,c] 的线性地址 out[r*7+c], C[0,0] 写入 out[0]=-18.
    out[r * 7 + c] = sum;
}
int main() {
    int source[108]{}, result[35]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 108; ++i) source[i] = (i * 7) % 13 - 6;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    matmul_naive_kernel<<<dim3(2, 1), dim3(4, 8)>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::check_indices(5, 7, [&](int r, int c) {
        int ref = 0;
        for (int k = 0; k < 9; ++k) ref += source[r * 9 + k] * source[45 + k * 7 + c];
        return result[r * 7 + c] == ref;
    });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
