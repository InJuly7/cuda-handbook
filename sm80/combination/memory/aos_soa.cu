/* demo-meta
{
  "id": "sm80.combination.memory.aos_soa",
  "title": "Array of structures and structure of arrays",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void aos_soa_kernel(const float2* in, float* x, float* y) {
    int i = threadIdx.x;
    x[i] = in[i].x;
    y[i] = in[i].y;
}
int main() {
    float2 source[32], *in = nullptr;
    float x[32], y[32], *dx = nullptr, *dy = nullptr;
    for (int i = 0; i < 32; ++i) source[i] = make_float2(float(i), float(100 - i));
    check(cudaMalloc(&in, sizeof(source)));
    check(cudaMalloc(&dx, sizeof(x)));
    check(cudaMalloc(&dy, sizeof(y)));
    check(cudaMemcpy(in, source, sizeof(source), cudaMemcpyHostToDevice));
    aos_soa_kernel<<<1, 32>>>(in, dx, dy);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(x, dx, sizeof(x), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y, dy, sizeof(y), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return x[i] == source[i].x && y[i] == source[i].y; });
    check(cudaFree(in));
    check(cudaFree(dx));
    check(cudaFree(dy));
}
