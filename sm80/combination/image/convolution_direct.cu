/* demo-meta
{
  "id": "sm80.combination.image.convolution_direct",
  "title": "Direct convolution with zero padding",
  "stage": "sm80",
  "kind": "combination",
  "topic": "image",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each output applies a filter to its neighbors; out-of-range samples contribute zero."
  ],
  "prerequisites": [
    "sm80.combination.image.image_blur",
    "sm80.cuda.memory.thread_private"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    171,
    177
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
    int i = blockIdx.x * 32 + threadIdx.x;
    if (i >= 37)
        return;
    int filter[3] = {2, -1, 3}, sum = 0;
    for (int k = -1; k <= 1; ++k)
        if (i + k >= 0 && i + k < 37)
            sum += filter[k + 1] * in[i + k];
    out[i] = sum;
}
int main() {
    int source[37]{}, result[37]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 37; ++i)
        source[i] = i % 11 - 5;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<2, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    const int filter[3] = {2, -1, 3};
    for (int i = 0; i < 37; ++i) {
        int ref = 0;
        for (int k = -1; k <= 1; ++k)
            if (i + k >= 0 && i + k < 37)
                ref += filter[k + 1] * source[i + k];
        assert(result[i] == ref);
    }
    check(cudaFree(input));
    check(cudaFree(output));
}
