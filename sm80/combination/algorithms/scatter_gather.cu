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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// Scatter: 每个输入线程向多个输出累加, 输出地址可能发生冲突.
__global__ void scatter_gather_scatter_kernel(const int* in, int* out) {
    int i = threadIdx.x;
    if (i >= 16) return;
    atomicAdd(out + i, 2 * in[i]);
    if (i > 0) atomicAdd(out + i - 1, in[i]);
    if (i < 15) atomicAdd(out + i + 1, in[i]);
}
// Gather: 每个输出线程独立收集所需输入并累加.
__global__ void scatter_gather_gather_kernel(const int* in, int* out) {
    int i = threadIdx.x;
    if (i >= 16) return;
    out[i] = 2 * in[i] + (i > 0 ? in[i - 1] : 0) + (i < 15 ? in[i + 1] : 0);
}
int main() {
    int source[16], a[16], b[16], *in = nullptr, *scatter_out = nullptr, *gather_out = nullptr;
    for (int i = 0; i < 16; ++i) source[i] = i % 7 - 3;
    CUDA_CHECK(cudaMalloc(&in, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&scatter_out, sizeof(a)));
    CUDA_CHECK(cudaMalloc(&gather_out, sizeof(b)));
    CUDA_CHECK(cudaMemcpy(in, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(scatter_out, 0, sizeof(a)));
    scatter_gather_scatter_kernel<<<1, 32>>>(in, scatter_out);
    CUDA_CHECK(cudaGetLastError());
    scatter_gather_gather_kernel<<<1, 32>>>(in, gather_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(a, scatter_out, sizeof(a), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b, gather_out, sizeof(b), cudaMemcpyDeviceToHost));
    verify::check_indices(16, [&](int i) {
        int ref = 2 * source[i] + (i > 0 ? source[i - 1] : 0) + (i < 15 ? source[i + 1] : 0);
        return a[i] == ref && b[i] == ref;
    });
    CUDA_CHECK(cudaFree(in));
    CUDA_CHECK(cudaFree(scatter_out));
    CUDA_CHECK(cudaFree(gather_out));
}
