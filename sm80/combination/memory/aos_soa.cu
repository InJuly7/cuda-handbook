/* demo-meta
{
  "id": "sm80.combination.memory.aos_soa",
  "title": "Array of structures and structure of arrays",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Separate field arrays permit contiguous loads of one field; conversion to SoA preserves every field value."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.float2_vector",
    "sm80.combination.memory.transpose_tiled"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    417,
    418,
    501,
    502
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

__global__ void aos_soa_kernel(const float2* in, float* x, float* y) {
    int i = threadIdx.x;
    // 将交错存储的结构体拆成连续字段数组, 使同一字段的访问可以合并.
    // AoS (Array of Structures, 结构体数组): x0,y0,x1,y1,... .
    // SoA (Structure of Arrays, 数组的结构体): x0,x1,... 和 y0,y1,... .
    // 以 SoA 单独访问 x 时, warp 的相邻 lane 访问相邻 4 字节元素.
    x[i] = in[i].x;
    y[i] = in[i].y;
}
int main() {
    float2 source[32], *in = nullptr;
    float x[32], y[32], *dx = nullptr, *dy = nullptr;
    for (int i = 0; i < 32; ++i) source[i] = make_float2(float(i), float(100 - i));
    CUDA_CHECK(cudaMalloc(&in, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&dx, sizeof(x)));
    CUDA_CHECK(cudaMalloc(&dy, sizeof(y)));
    CUDA_CHECK(cudaMemcpy(in, source, sizeof(source), cudaMemcpyHostToDevice));
    aos_soa_kernel<<<1, 32>>>(in, dx, dy);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(x, dx, sizeof(x), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y, dy, sizeof(y), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return x[i] == source[i].x && y[i] == source[i].y; });
    CUDA_CHECK(cudaFree(in));
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));
}
