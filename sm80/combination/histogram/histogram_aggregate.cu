/* demo-meta
{
  "id": "sm80.combination.histogram.histogram_aggregate",
  "title": "histogram aggregate",
  "stage": "sm80",
  "kind": "combination",
  "topic": "histogram",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each thread aggregates runs in a contiguous segment and submits one atomic operation per run."
  ],
  "prerequisites": [
    "sm80.combination.histogram.histogram_global",
    "sm80.cuda.memory.thread_private"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    220,
    224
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
    int start = (blockIdx.x * 32 + threadIdx.x) * 4, previous = -1, count = 0;
    for (int i = start; i < 103 && i < start + 4; ++i) {
        int bin = in[i];
        if (bin == previous)
            ++count;
        else {
            if (count)
                atomicAdd(out + previous, count);
            previous = bin;
            count = 1;
        }
    }
    if (count)
        atomicAdd(out + previous, count);
}
int main() {
    int source[103]{}, result[7]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 103; ++i)
        source[i] = (i / 5 + i % 3) % 7;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<4, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    for (int k = 0; k < 7; ++k) {
        int ref = 0;
        for (int i = 0; i < 103; ++i)
            ref += source[i] == k;
        assert(result[k] == ref);
    }
    check(cudaFree(input));
    check(cudaFree(output));
}
