/* demo-meta
{
  "id": "sm80.combination.execution.grid_stride",
  "title": "Grid-stride loop",
  "stage": "sm80",
  "kind": "combination",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each lane processes a disjoint arithmetic progression; a fixed grid handles a nonmultiple of block size."
  ],
  "prerequisites": [
    "sm80.combination.execution.predicated_tail",
    "sm80.cuda.execution.grid_dim"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    63,
    67,
    220,
    223
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void grid_stride_kernel(const int* in, int* out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 103; i += gridDim.x * blockDim.x) out[i] = in[i] + 2;
}
int main() {
    int source[103]{}, result[103]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 103; ++i) source[i] = i - 50;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    grid_stride_kernel<<<2, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int i) { return source[i] + 2; });
    check(cudaFree(input));
    check(cudaFree(output));
}
