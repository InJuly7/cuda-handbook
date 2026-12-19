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
    __shared__ int tile[8][9];
    int x = blockIdx.x * 8 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y;
    if (x < 13 && y < 11)
        tile[threadIdx.y][threadIdx.x] = in[y * 13 + x];
    __syncthreads();
    x = blockIdx.y * 8 + threadIdx.x;
    y = blockIdx.x * 8 + threadIdx.y;
    if (x < 11 && y < 13)
        out[y * 11 + x] = tile[threadIdx.x][threadIdx.y];
}
int main() {
    int source[143]{}, result[143]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 143; ++i)
        source[i] = i * 3 - 9;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<dim3(2, 2), dim3(8, 8)>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    for (int y = 0; y < 11; ++y)
        for (int x = 0; x < 13; ++x)
            assert(result[x * 11 + y] == source[y * 13 + x]);
    check(cudaFree(input));
    check(cudaFree(output));
}
