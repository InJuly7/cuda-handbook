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
    int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= 5 || c >= 7)
        return;
    int sum = 0;
    for (int k = 0; k < 9; ++k)
        sum += in[r * 9 + k] * in[45 + k * 7 + c];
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
    demo<<<dim3(2, 1), dim3(4, 8)>>>(input, output);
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
