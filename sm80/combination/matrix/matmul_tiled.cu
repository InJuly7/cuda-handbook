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
    __shared__ int a[4][4], b[4][4];
    int x = threadIdx.x, y = threadIdx.y, r = blockIdx.y * 4 + y, c = blockIdx.x * 4 + x;
    int sum = 0;
    for (int tile = 0; tile < 9; tile += 4) {
        a[y][x] = (r < 5 && tile + x < 9) ? in[r * 9 + tile + x] : 0;
        b[y][x] = (tile + y < 9 && c < 7) ? in[45 + (tile + y) * 7 + c] : 0;
        __syncthreads();
        for (int k = 0; k < 4; ++k)
            sum += a[y][k] * b[k][x];
        __syncthreads();
    }
    if (r < 5 && c < 7)
        out[r * 7 + c] = sum;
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
    demo<<<dim3(2, 2), dim3(4, 4)>>>(input, output);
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
