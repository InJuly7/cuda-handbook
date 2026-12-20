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

__global__ void histogram_aggregate_kernel(const int* in, int* out) {
    int start = (blockIdx.x * 32 + threadIdx.x) * 4, previous = -1, count = 0;
    for (int i = start; i < 103 && i < start + 4; ++i) {
        int bin = in[i];
        // 线程先合并连续相同的 key, 每段相同 key 只进行一次 atomicAdd.
        if (bin == previous)
            ++count;
        else {
            if (count) atomicAdd(out + previous, count);
            previous = bin;
            count = 1;
        }
    }
    if (count) atomicAdd(out + previous, count);
}
int main() {
    int source[103]{}, result[7]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 103; ++i) source[i] = (i / 5 + i % 3) % 7;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    histogram_aggregate_kernel<<<4, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int k) {
        int ref = 0;
        for (int i = 0; i < 103; ++i) ref += source[i] == k;
        return ref;
    });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
