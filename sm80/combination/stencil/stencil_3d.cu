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
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, z = blockIdx.z;
    if (x >= 6 || y >= 5 || z >= 5)
        return;
    int i = z * 30 + y * 6 + x;
    int value = in[i];
    if (x > 0 && x < 5 && y > 0 && y < 4 && z > 0 && z < 4)
        value = 2 * value + in[i - 1] + in[i + 1] + in[i - 6] + in[i + 6] + in[i - 30] + in[i + 30];
    out[i] = value;
}
int main() {
    int source[150]{}, result[150]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 150; ++i)
        source[i] = (i * 7) % 19;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<dim3(2, 2, 5), dim3(4, 4)>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    for (int z = 0; z < 5; ++z)
        for (int y = 0; y < 5; ++y)
            for (int x = 0; x < 6; ++x) {
                int i = z * 30 + y * 6 + x;
                int ref = source[i];
                if (x > 0 && x < 5 && y > 0 && y < 4 && z > 0 && z < 4)
                    ref = 2 * source[i] + source[i - 1] + source[i + 1] + source[i - 6] + source[i + 6] +
                          source[i - 30] + source[i + 30];
                assert(result[i] == ref);
            }
    check(cudaFree(input));
    check(cudaFree(output));
}
