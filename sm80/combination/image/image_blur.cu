/* demo-meta
{
  "id": "sm80.combination.image.image_blur",
  "title": "Neighborhood average with boundary checks",
  "stage": "sm80",
  "kind": "combination",
  "topic": "image",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Every valid neighboring pixel contributes; borders divide by the number of present neighbors."
  ],
  "prerequisites": [
    "sm80.combination.image.grayscale"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    81,
    84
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

__global__ void image_blur_kernel(const int* in, int* out) {
    // 图像宽 7, 高 5. 每个线程计算一个输出像素的全局坐标 (x,y).
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    // 2 个 4x8 block 覆盖 8x8 个位置, 只有 x<7 且 y<5 的线程参与计算.
    if (x >= 7 || y >= 5) return;
    int sum = 0, count = 0;
    // dx 和 dy 均取 -1, 0, 1, 遍历以 (x,y) 为中心的 3x3 窗口.
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            int xx = x + dx, yy = y + dy;
            // (xx,yy) 是当前邻域像素的列/行坐标, 只有在图像内部时才读取并累计数量.
            if (xx >= 0 && xx < 7 && yy >= 0 && yy < 5) {
                sum += in[yy * 7 + xx];
                ++count;
            }
        }
    // 除以窗口内实际有效的像素数量 (包含中心像素), int 除法舍去小数部分.
    // 左上角 (0,0) 的窗口仅有 4 个像素: 0, 1, 49, 64, 得到 out[0]=114/4=28.
    // 内部 (1,1) 的窗口有 9 个像素: 0, 1, 4, 49, 64, 81, 2, 31, 62, 得到 out[8]=294/9=32.
    out[y * 7 + x] = sum / count;
}
int main() {
    int source[35]{}, result[35]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 35; ++i) source[i] = i * i % 97;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    image_blur_kernel<<<dim3(2, 1), dim3(4, 8)>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::check_indices(5, 7, [&](int y, int x) {
        int sum = 0, count = 0;
        for (int yy = 0; yy < 5; ++yy)
            for (int xx = 0; xx < 7; ++xx)
                if (abs(xx - x) <= 1 && abs(yy - y) <= 1) {
                    sum += source[yy * 7 + xx];
                    ++count;
                }
        return result[y * 7 + x] == sum / count;
    });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
