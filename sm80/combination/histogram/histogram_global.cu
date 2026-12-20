/* demo-meta
{
  "id": "sm80.combination.histogram.histogram_global",
  "title": "histogram global",
  "stage": "sm80",
  "kind": "combination",
  "topic": "histogram",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Atomic global increments count every key despite collisions."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add",
    "sm80.combination.execution.predicated_tail"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    211,
    216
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

__global__ void histogram_global_kernel(const int* in, int* out) {
    int i = blockIdx.x * 32 + threadIdx.x;
    // 输入 key 直接作为 bin 索引, 使用原子操作处理相同 key 的写入冲突.
    if (i < 103) atomicAdd(out + in[i], 1);
}
int main() {
    int source[103]{}, result[7]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 103; ++i) source[i] = (i / 5 + i % 3) % 7;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    histogram_global_kernel<<<4, 32>>>(input, output);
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
