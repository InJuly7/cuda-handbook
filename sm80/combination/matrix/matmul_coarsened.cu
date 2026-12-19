/* demo-meta
{
  "id": "sm80.combination.matrix.matmul_coarsened",
  "title": "Thread-coarsened matrix multiplication",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each thread keeps two accumulators for adjacent output tiles, reusing an A tile across both."
  ],
  "prerequisites": [
    "sm80.combination.matrix.matmul_tiled",
    "sm80.cuda.memory.thread_private"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    160,
    163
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

__global__ void demo(const int* in, int* out) {
    __shared__ int a[4][4], b[4][8];
    int x = threadIdx.x, y = threadIdx.y, r = blockIdx.y * 4 + y;
    int accum[2] = {0, 0};
    for (int k0 = 0; k0 < 9; k0 += 4) {
        a[y][x] = (r < 5 && k0 + x < 9) ? in[r * 9 + k0 + x] : 0;
        for (int j = 0; j < 2; ++j) {
            int c = x + 4 * j;
            b[y][c] = (k0 + y < 9 && c < 7) ? in[45 + (k0 + y) * 7 + c] : 0;
        }
        __syncthreads();
        for (int k = 0; k < 4; ++k)
            for (int j = 0; j < 2; ++j)
                accum[j] += a[y][k] * b[k][x + 4 * j];
        __syncthreads();
    }
    for (int j = 0; j < 2; ++j)
        if (r < 5 && x + 4 * j < 7)
            out[r * 7 + x + 4 * j] = accum[j];
}
int main() {
    int source[108]{}, result[35]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 108; ++i)
        source[i] = (i * 7) % 13 - 6;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<dim3(1, 2), dim3(4, 4)>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 7; ++c) {
            int ref = 0;
            for (int k = 0; k < 9; ++k)
                ref += source[r * 9 + k] * source[45 + k * 7 + c];
            assert(result[r * 7 + c] == ref);
        }
    check(cudaFree(input));
    check(cudaFree(output));
}
