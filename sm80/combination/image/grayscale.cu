/* demo-meta
{
  "id": "sm80.combination.image.grayscale",
  "title": "Independent pixel conversion",
  "stage": "sm80",
  "kind": "combination",
  "topic": "image",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Channels are combined independently per pixel; two-dimensional indexing maps each valid pixel once."
  ],
  "prerequisites": [
    "sm80.cuda.execution.dim3",
    "sm80.combination.execution.predicated_tail"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    47,
    49,
    74,
    80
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

__global__ void grayscale_kernel(const int* in, int* out) {
    // 输入图像宽 7, 高 5, 使用 2 个 4x8 的 block 覆盖 8x8 个像素坐标.
    // x 和 y 分别为全局列坐标和行坐标, 每个有效线程处理一个像素.
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    // x=7 或 y>=5 的线程越界, 不读取或写入图像.
    if (x < 7 && y < 5) {
        // pixel=y*7+x, RGB 交错存储在 in[3*pixel], in[3*pixel+1], in[3*pixel+2].
        int pixel = y * 7 + x;
        // 加权灰度值=(R+2*G+B)/4, 使用 int 除法, 小数部分舍去.
        // (x,y)=(0,0): R=0,G=1,B=2, out[0]=(0+2*1+2)/4=1.
        // (x,y)=(1,0): R=3,G=4,B=5, out[1]=(3+2*4+5)/4=4.
        out[pixel] = (in[3 * pixel] + 2 * in[3 * pixel + 1] + in[3 * pixel + 2]) / 4;
    }
}
int main() {
    // 7*5 个 RGB 像素需要 105 个 int, 灰度图只需每像素 1 个 int, 共 35 个.
    int source[105]{}, result[35]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 105; ++i) source[i] = i % 23;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    grayscale_kernel<<<dim3(2, 1), dim3(4, 8)>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int i) { return (source[3 * i] + 2 * source[3 * i + 1] + source[3 * i + 2]) / 4; });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
