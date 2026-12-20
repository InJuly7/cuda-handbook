/* demo-meta
{
  "id": "sm80.combination.image.convolution_halo",
  "title": "convolution halo",
  "stage": "sm80",
  "kind": "combination",
  "topic": "image",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Shared tile includes two halo entries; no thread leaves before the tile barrier."
  ],
  "prerequisites": [
    "sm80.combination.image.convolution_direct",
    "sm80.cuda.memory.constant_memory",
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    182,
    187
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

__constant__ int filter[3];
__global__ void convolution_halo_kernel(const int* in, int* out) {
    // 将 32 个内部元素及左右各一个 halo 存入 shared memory, 覆盖所有 filter 窗口.
    __shared__ int tile[34];
    int t = threadIdx.x, base = blockIdx.x * 32;
    for (int j = t; j < 34; j += 32) {
        int i = base + j - 1;
        tile[j] = (i >= 0 && i < 37) ? in[i] : 0;
    }
    __syncthreads();
    int i = base + t;
    if (i < 37) out[i] = tile[t] * filter[0] + tile[t + 1] * filter[1] + tile[t + 2] * filter[2];
}
int main() {
    int source[37]{}, result[37]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 37; ++i) source[i] = i % 11 - 5;
    const int weights[3] = {2, -1, 3};
    CUDA_CHECK(cudaMemcpyToSymbol(filter, weights, sizeof(weights)));
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    convolution_halo_kernel<<<2, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    const int filter[3] = {2, -1, 3};
    verify::generated(result, [&](int i) {
        int ref = 0;
        for (int k = -1; k <= 1; ++k)
            if (i + k >= 0 && i + k < 37) ref += filter[k + 1] * source[i + k];
        return ref;
    });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
