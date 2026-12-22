/* demo-meta
{
  "id": "sm80.combination.scan.scan_coarsened",
  "title": "Three-phase coarsened scan",
  "stage": "sm80",
  "kind": "combination",
  "topic": "scan",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Lanes scan local groups, collectively scan group totals, then add the previous group prefix to local results."
  ],
  "prerequisites": [
    "sm80.combination.scan.scan_exclusive",
    "sm80.cuda.memory.thread_private"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    267,
    269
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

__global__ void scan_coarsened_kernel(const int* in, int* out) {
    int t = threadIdx.x;
    // 每个线程先计算组内前缀和, 其中最后一个值就是该组总和.
    int p[3] = {in[3 * t], 0, 0};
    p[1] = p[0] + in[3 * t + 1];
    p[2] = p[1] + in[3 * t + 2];
    // 第二阶段只扫描每组的 total, 32 个 lane 并行处理 96 个元素.
    int sum = p[2];
    for (int stride = 1; stride < 32; stride *= 2) {
        int prior = __shfl_up_sync(0xffffffff, sum, stride);
        if (t >= stride) sum += prior;
    }
    // 从组间 inclusive scan 中减去当前组总和, 得到该组的 exclusive offsets.
    int offset = sum - p[2];
    // 第三阶段将此前所有组的总和加到本组每个前缀结果上.
    for (int j = 0; j < 3; ++j) out[t * 3 + j] = offset + p[j];
}
int main() {
    int source[96]{}, result[96]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 96; ++i) source[i] = i % 13 - 4;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    scan_coarsened_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int sum = 0;
    verify::generated(result, [&](int i) { return sum += source[i]; });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
