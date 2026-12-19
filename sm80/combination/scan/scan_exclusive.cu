/* demo-meta
{
  "id": "sm80.combination.scan.scan_exclusive",
  "title": "Inclusive to exclusive prefix scan",
  "stage": "sm80",
  "kind": "combination",
  "topic": "scan",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Warp shuffle computes an inclusive prefix, then each lane subtracts its original element to obtain an exclusive prefix."
  ],
  "prerequisites": [
    "sm80.combination.scan.kogge_stone",
    "sm80.cuda.warp.shfl_up_sync"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    259,
    260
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

__global__ void scan_exclusive_kernel(const int* in, int* out) {
    int t = threadIdx.x, original = in[t], sum = original;
    for (int stride = 1; stride < 32; stride *= 2) {
        int prior = __shfl_up_sync(0xffffffff, sum, stride);
        if (t >= stride) sum += prior;
    }
    out[t] = sum - original;
}
int main() {
    int source[32]{}, result[32]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 32; ++i) source[i] = i % 9 - 4;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    scan_exclusive_kernel<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int sum = 0;
    verify::generated(result, [&](int i) {
        int expected = sum;
        sum += source[i];
        return expected;
    });
    check(cudaFree(input));
    check(cudaFree(output));
}
