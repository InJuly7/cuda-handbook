/* demo-meta
{
  "id": "sm80.combination.execution.grid_stride",
  "title": "Grid-stride loop",
  "stage": "sm80",
  "kind": "combination",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each lane processes a disjoint arithmetic progression; a fixed grid handles a nonmultiple of block size."
  ],
  "prerequisites": [
    "sm80.combination.execution.predicated_tail",
    "sm80.cuda.execution.grid_dim"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    63,
    67,
    220,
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

__global__ void grid_stride_kernel(const int* in, int* out) {
    // 输入有 103 个元素, grid 启动 2 个 block, 每个 block 32 个线程, 总共 64 个线程.
    // 初始 i=blockIdx.x*blockDim.x+threadIdx.x, 得到线程在整个 grid 中的线性编号.
    // 步长 gridDim.x*blockDim.x=64, 每个线程处理 i, i+64, i+128, ... 中小于 103 的索引.
    // block 0 的 T0 处理 0 和 64, block 1 的 T0 处理 32 和 96.
    // block 1 的 T6 处理 38 和 102, T7 只处理 39, 因为下一索引 103 已越界.
    // in[i]=i-50, out[i]=in[i]+2. block 0 的 T0 写入 out[0]=-48, out[64]=16.
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 103; i += gridDim.x * blockDim.x) out[i] = in[i] + 2;
}
int main() {
    int source[103]{}, result[103]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 103; ++i) source[i] = i - 50;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    grid_stride_kernel<<<2, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int i) { return source[i] + 2; });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
