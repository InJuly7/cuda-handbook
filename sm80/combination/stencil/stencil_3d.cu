/* demo-meta
{
  "id": "sm80.combination.stencil.stencil_3d",
  "title": "Seven-point 3D stencil",
  "stage": "sm80",
  "kind": "combination",
  "topic": "stencil",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "One thread updates each interior point; fixed boundary values remain unchanged."
  ],
  "prerequisites": [
    "sm80.cuda.execution.dim3",
    "sm80.combination.image.convolution_direct"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    191,
    197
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

__global__ void stencil_3d_kernel(const int* in, int* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, z = blockIdx.z;
    if (x >= 6 || y >= 5 || z >= 5) return;
    int i = z * 30 + y * 6 + x;
    int value = in[i];
    // 内部点读取六个轴向邻居更新结果, 边界点直接保留原值.
    if (x > 0 && x < 5 && y > 0 && y < 4 && z > 0 && z < 4)
        value = 2 * value + in[i - 1] + in[i + 1] + in[i - 6] + in[i + 6] + in[i - 30] + in[i + 30];
    out[i] = value;
}
int main() {
    int source[150]{}, result[150]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 150; ++i) source[i] = (i * 7) % 19;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    stencil_3d_kernel<<<dim3(2, 2, 5), dim3(4, 4)>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int i) {
        int x = i % 6, y = (i / 6) % 5, z = i / 30;
        int ref = source[i];
        if (x > 0 && x < 5 && y > 0 && y < 4 && z > 0 && z < 4)
            ref = 2 * source[i] + source[i - 1] + source[i + 1] + source[i - 6] + source[i + 6] + source[i - 30] + source[i + 30];
        return ref;
    });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
