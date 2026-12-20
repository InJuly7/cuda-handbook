/* demo-meta
{
  "id": "sm80.combination.algorithms.cutoff_binning",
  "title": "Cutoff neighborhood binning",
  "stage": "sm80",
  "kind": "combination",
  "topic": "algorithms",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Sorted spatial bins make only nearby candidate points available to a gather; an explicit cutoff matches brute-force output."
  ],
  "prerequisites": [
    "sm80.combination.algorithms.scatter_gather",
    "sm80.combination.sparse.spmv_csr"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    435,
    439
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

__global__ void cutoff_binning_kernel(const int* in, int* out) {
    int x = threadIdx.x;
    if (x >= 16) return;
    int bin = x / 4, total = 0;
    // bin 宽度为 4, 截断距离为 3, 因此只需要检查当前 bin 和相邻 bin.
    for (int b = bin - 1; b <= bin + 1; ++b)
        if (b >= 0 && b < 4) {
            for (int j = in [12 + b]; j < in[13 + b]; ++j) {
                int diff = x - in[j];
                if (diff >= -3 && diff <= 3) total += in[6 + j];
            }
        }
    out[x] = total;
}
int main() {
    int source[17]{}, result[16]{};
    int *input = nullptr, *output = nullptr;
    int v[17] = {1, 3, 7, 8, 14, 15, 5, -2, 6, 4, 7, -3, 0, 2, 3, 4, 6};
    for (int i = 0; i < 17; ++i) source[i] = v[i];
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    cutoff_binning_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int x) {
        int ref = 0;
        for (int j = 0; j < 6; ++j)
            if (abs(x - source[j]) <= 3) ref += source[6 + j];
        return ref;
    });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
