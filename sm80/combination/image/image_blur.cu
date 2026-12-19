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
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void demo(const int* in, int* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= 7 || y >= 5)
        return;
    int sum = 0, count = 0;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            int xx = x + dx, yy = y + dy;
            if (xx >= 0 && xx < 7 && yy >= 0 && yy < 5) {
                sum += in[yy * 7 + xx];
                ++count;
            }
        }
    out[y * 7 + x] = sum / count;
}
int main() {
    int source[35]{}, result[35]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 35; ++i)
        source[i] = i * i % 97;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<dim3(2, 1), dim3(4, 8)>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 7; ++x) {
            int sum = 0, count = 0;
            for (int yy = 0; yy < 5; ++yy)
                for (int xx = 0; xx < 7; ++xx)
                    if (abs(xx - x) <= 1 && abs(yy - y) <= 1) {
                        sum += source[yy * 7 + xx];
                        ++count;
                    }
            assert(result[y * 7 + x] == sum / count);
        }
    check(cudaFree(input));
    check(cudaFree(output));
}
