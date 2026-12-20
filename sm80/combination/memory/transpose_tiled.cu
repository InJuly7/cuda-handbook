/* demo-meta
{
  "id": "sm80.combination.memory.transpose_tiled",
  "title": "Coalesced tiled transpose",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A padded shared tile changes row-major loads into row-major stores after transposition, including partial tiles."
  ],
  "prerequisites": [
    "sm80.combination.matrix.matmul_tiled"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    146,
    154
  ],
  "warp_reason": "A 64-thread tile demonstrates access reordering across warps."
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

__global__ void transpose_tiled_kernel(const int* in, int* out) {
    // shared tile 多分配一列, 减少转置读取时的 bank conflict.
    __shared__ int tile[8][9];
    int x = blockIdx.x * 8 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y;
    if (x < 13 && y < 11) tile[threadIdx.y][threadIdx.x] = in[y * 13 + x];
    __syncthreads();
    // 交换 block 坐标以及 shared memory 的行列索引, 完成转置.
    x = blockIdx.y * 8 + threadIdx.x;
    y = blockIdx.x * 8 + threadIdx.y;
    if (x < 11 && y < 13) out[y * 11 + x] = tile[threadIdx.x][threadIdx.y];
}
int main() {
    int source[143]{}, result[143]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 143; ++i) source[i] = i * 3 - 9;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    transpose_tiled_kernel<<<dim3(2, 2), dim3(8, 8)>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::check_indices(11, 13, [&](int y, int x) { return result[x * 11 + y] == source[y * 13 + x]; });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
