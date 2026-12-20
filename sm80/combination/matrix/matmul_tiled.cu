/* demo-meta
{
  "id": "sm80.combination.matrix.matmul_tiled",
  "title": "Shared-memory tiled matrix multiplication",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Both operands are staged once per tile; all threads participate in barriers while invalid loads are zero filled."
  ],
  "prerequisites": [
    "sm80.combination.matrix.matmul_naive",
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    126,
    140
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

__global__ void matmul_tiled_kernel(const int* in, int* out) {
    __shared__ int a[4][4], b[4][4];
    int x = threadIdx.x, y = threadIdx.y, r = blockIdx.y * 4 + y, c = blockIdx.x * 4 + x;
    int sum = 0;
    for (int tile = 0; tile < 9; tile += 4) {
        // 协作加载 A 和 B 的 tile, 对越界元素补 0.
        a[y][x] = (r < 5 && tile + x < 9) ? in[r * 9 + tile + x] : 0;
        b[y][x] = (tile + y < 9 && c < 7) ? in[45 + (tile + y) * 7 + c] : 0;
        __syncthreads();
        // 复用 shared memory 中的行和列计算当前输出, 计算完成后才能覆盖 tile.
        for (int k = 0; k < 4; ++k) sum += a[y][k] * b[k][x];
        __syncthreads();
    }
    if (r < 5 && c < 7) out[r * 7 + c] = sum;
}
int main() {
    int source[108]{}, result[35]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 108; ++i) source[i] = (i * 7) % 13 - 6;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    matmul_tiled_kernel<<<dim3(2, 2), dim3(4, 4)>>>(input, output);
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
