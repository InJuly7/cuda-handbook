/* demo-meta
{
  "id": "sm80.combination.algorithms.scatter_gather",
  "title": "Scatter versus gather",
  "stage": "sm80",
  "kind": "combination",
  "topic": "algorithms",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Input-centric scatter uses atomics for overlapping outputs; output-centric gather accumulates privately. Both compute the same weighted neighborhood."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add",
    "sm80.combination.image.convolution_direct"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    408,
    414,
    427,
    431,
    449,
    450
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

__global__ void scatter_gather_scatter_kernel(const int* in, int* out) {
    int i = threadIdx.x;
    if (i >= 16) return;
    atomicAdd(out + i, 2 * in[i]);
    if (i > 0) atomicAdd(out + i - 1, in[i]);
    if (i < 15) atomicAdd(out + i + 1, in[i]);
}
__global__ void scatter_gather_gather_kernel(const int* in, int* out) {
    int i = threadIdx.x;
    if (i >= 16) return;
    out[i] = 2 * in[i] + (i > 0 ? in[i - 1] : 0) + (i < 15 ? in[i + 1] : 0);
}
int main() {
    int source[16], a[16], b[16], *in = nullptr, *scatter_out = nullptr, *gather_out = nullptr;
    for (int i = 0; i < 16; ++i) source[i] = i % 7 - 3;
    check(cudaMalloc(&in, sizeof(source)));
    check(cudaMalloc(&scatter_out, sizeof(a)));
    check(cudaMalloc(&gather_out, sizeof(b)));
    check(cudaMemcpy(in, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(scatter_out, 0, sizeof(a)));
    scatter_gather_scatter_kernel<<<1, 32>>>(in, scatter_out);
    check(cudaGetLastError());
    scatter_gather_gather_kernel<<<1, 32>>>(in, gather_out);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(a, scatter_out, sizeof(a), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b, gather_out, sizeof(b), cudaMemcpyDeviceToHost));
    verify::check_indices(16, [&](int i) {
        int ref = 2 * source[i] + (i > 0 ? source[i - 1] : 0) + (i < 15 ? source[i + 1] : 0);
        return a[i] == ref && b[i] == ref;
    });
    check(cudaFree(in));
    check(cudaFree(scatter_out));
    check(cudaFree(gather_out));
}
