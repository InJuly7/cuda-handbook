/* demo-meta
{
  "id": "sm80.combination.reduction.coarsened_reduction",
  "title": "Hierarchical coarsened reduction",
  "stage": "sm80",
  "kind": "combination",
  "topic": "reduction",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each lane sums a strided subset in registers; each block reduces once and contributes one atomic addition."
  ],
  "prerequisites": [
    "sm80.combination.reduction.block_reduction",
    "sm80.combination.execution.grid_stride",
    "sm80.cuda.memory.atomic_add"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    243,
    247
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

__global__ void coarsened_reduction_kernel(const int* in, int* out) {
    __shared__ int s[32];
    int t = threadIdx.x, partial = 0;
    // 每个线程先在寄存器中累加多个输入元素, 然后进行 block 归约.
    // 3 个 block 共 96 个线程, grid-stride 步长为 96, 覆盖全部 257 个输入.
    for (int i = blockIdx.x * 32 + t; i < 257; i += gridDim.x * blockDim.x) partial += in[i];
    s[t] = partial;
    __syncthreads();
    for (int stride = 16; stride > 0; stride /= 2) {
        if (t < stride) s[t] += s[t + stride];
        __syncthreads();
    }
    // block 局部结果合并后, 每个 block 只需要一次全局 atomicAdd.
    if (t == 0) atomicAdd(out, s[0]);
}
int main() {
    int source[257]{}, result[1]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 257; ++i) source[i] = i % 17 - 3;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    coarsened_reduction_kernel<<<3, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int ref = 0;
    for (int x : source) ref += x;
    verify::require(result[0] == ref);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
