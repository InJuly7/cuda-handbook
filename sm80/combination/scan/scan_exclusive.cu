/* demo-meta
{
  "id": "sm80.combination.scan.scan_exclusive",
  "title": "Inclusive to exclusive prefix scan",
  "stage": "sm80",
  "kind": "combination",
  "topic": "scan",
  "target": "sm_80",
  "learned": true,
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void scan_exclusive_kernel(const int* in, int* out) {
    int t = threadIdx.x, original = in[t], sum = original;
    for (int stride = 1; stride < 32; stride *= 2) {
        // __shfl_up_sync(mask, value, delta) 从 lane t-delta 读取上一轮的寄存器值.
        // 所有 32 个 lane 调用 shuffle, 只有 t >= stride 的 lane 才将返回值加入 sum.
        int prior = __shfl_up_sync(0xffffffff, sum, stride);
        if (t >= stride) sum += prior;
    }
    // 从 inclusive 前缀和中减去当前元素, 得到 exclusive 前缀和.
    out[t] = sum - original;
}
int main() {
    int source[32]{}, result[32]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 32; ++i) source[i] = i % 9 - 4;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    scan_exclusive_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int sum = 0;
    verify::generated(result, [&](int i) {
        int expected = sum;
        sum += source[i];
        return expected;
    });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
