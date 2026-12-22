/* demo-meta
{
  "id": "sm80.combination.scan.kogge_stone",
  "title": "Kogge-Stone inclusive scan",
  "stage": "sm80",
  "kind": "combination",
  "topic": "scan",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Double-buffered shared storage prevents read/write races at each doubling step; output equals a serial prefix sum."
  ],
  "prerequisites": [
    "sm80.combination.reduction.block_reduction"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    254,
    259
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

__global__ void kogge_stone_kernel(const int* in, int* out) {
    __shared__ int buffers[2][32];
    int t = threadIdx.x, current = 0;
    buffers[current][t] = in[t];
    __syncthreads();
    // 第 k 轮融合距离 2^k 的前缀, 5 轮后每个 lane 得到 [0, t] 的和.
    for (int stride = 1; stride < 32; stride *= 2) {
        int sum = buffers[current][t];
        if (t >= stride) sum += buffers[current][t - stride];
        // 每轮将结果写入另一块 buffer, 确保读取仍然使用上一轮的数据.
        buffers[current ^ 1][t] = sum;
        __syncthreads();
        // 同步后所有 lane 才交换读写 buffer, 防止下一轮覆盖仍在读取的数据.
        current ^= 1;
    }
    out[t] = buffers[current][t];
}
int main() {
    int source[32]{}, result[32]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 32; ++i) source[i] = i % 7 - 2;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    kogge_stone_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int ref = 0;
    verify::generated(result, [&](int i) { return ref += source[i]; });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
