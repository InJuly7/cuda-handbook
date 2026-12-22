/* demo-meta
{
  "id": "sm80.combination.reduction.block_reduction",
  "title": "Shared-memory reduction tree",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A balanced tree reduces 64 inputs with adjacent-lane active groups and shared synchronization between levels."
  ],
  "prerequisites": [
    "sm80.cuda.synchronization.syncthreads",
    "sm80.cuda.memory.thread_private"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    230,
    243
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

__global__ void block_reduction_kernel(const int* in, int* out) {
    __shared__ int s[32];
    int t = threadIdx.x;
    // 32 个线程各自加载间隔 32 的两个元素, 每次加载的相邻 lane 地址连续.
    s[t] = in[t] + in[t + 32];
    __syncthreads();
    // 树形归约每一层累加相邻部分结果, 将参与的线程数减半.
    // stride 依次为 16, 8, 4, 2, 1; 前 stride 个 lane 更新结果.
    // 每层的 __syncthreads() 都由整个 block 执行, 即使部分 lane 已不参与加法.
    for (int stride = 16; stride > 0; stride /= 2) {
        if (t < stride) s[t] += s[t + stride];
        __syncthreads();
    }
    if (t == 0) out[0] = s[0];
}
int main() {
    int source[64]{}, result[1]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 64; ++i) source[i] = i % 9 - 4;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    block_reduction_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int ref = 0;
    for (int x : source) ref += x;
    verify::require(result[0] == ref);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
