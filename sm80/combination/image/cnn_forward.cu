/* demo-meta
{
  "id": "sm80.combination.image.cnn_forward",
  "title": "Batched multichannel convolution",
  "stage": "sm80",
  "kind": "combination",
  "topic": "image",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Grid coordinates cover output pixels, channels and batches; each thread accumulates over input channels and filter positions."
  ],
  "prerequisites": [
    "sm80.combination.image.convolution_direct",
    "sm80.cuda.execution.dim3"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    386,
    389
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
    int x = threadIdx.x, y = threadIdx.y, m = blockIdx.y, n = blockIdx.z;
    if (x >= 3 || y >= 3)
        return;
    int sum = 0;
    for (int c = 0; c < 2; ++c)
        for (int ky = 0; ky < 2; ++ky)
            for (int kx = 0; kx < 3; ++kx)
                sum += in[((n * 2 + c) * 4 + y + ky) * 5 + x + kx] * in[80 + (((m * 2 + c) * 2 + ky) * 3 + kx)];
    out[((n * 2 + m) * 3 + y) * 3 + x] = sum;
}
int main() {
    int source[104]{}, result[36]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 80; ++i)
        source[i] = i % 9 - 4;
    for (int i = 80; i < 104; ++i)
        source[i] = i % 5 - 2;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<dim3(1, 2, 2), dim3(4, 8)>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    for (int n = 0; n < 2; ++n)
        for (int m = 0; m < 2; ++m)
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 3; ++x) {
                    int ref = 0;
                    for (int c = 0; c < 2; ++c)
                        for (int ky = 0; ky < 2; ++ky)
                            for (int kx = 0; kx < 3; ++kx)
                                ref += source[((n * 2 + c) * 4 + y + ky) * 5 + x + kx] *
                                       source[80 + (((m * 2 + c) * 2 + ky) * 3 + kx)];
                    assert(result[((n * 2 + m) * 3 + y) * 3 + x] == ref);
                }
    check(cudaFree(input));
    check(cudaFree(output));
}
