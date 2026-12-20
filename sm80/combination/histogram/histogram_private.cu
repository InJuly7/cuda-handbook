/* demo-meta
{
  "id": "sm80.combination.histogram.histogram_private",
  "title": "histogram private",
  "stage": "sm80",
  "kind": "combination",
  "topic": "histogram",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Block-private shared bins reduce updates to the global histogram; a final atomic merge combines blocks."
  ],
  "prerequisites": [
    "sm80.combination.histogram.histogram_global",
    "sm80.cuda.synchronization.syncthreads",
    "sm80.combination.execution.grid_stride"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    217,
    223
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

__global__ void histogram_private_kernel(const int* in, int* out) {
    // 每个 block 先统计自己的直方图, 再将局部 bin 合并到全局直方图.
    __shared__ int bins[7];
    int t = threadIdx.x;
    if (t < 7) bins[t] = 0;
    __syncthreads();
    for (int i = blockIdx.x * 32 + t; i < 103; i += gridDim.x * 32) atomicAdd(bins + in[i], 1);
    __syncthreads();
    if (t < 7) atomicAdd(out + t, bins[t]);
}
int main() {
    int source[103]{}, result[7]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 103; ++i) source[i] = (i / 5 + i % 3) % 7;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    histogram_private_kernel<<<2, 32>>>(input, output);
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
