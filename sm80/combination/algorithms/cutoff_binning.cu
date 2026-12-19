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
    int x = threadIdx.x;
    if (x >= 16)
        return;
    int bin = x / 4, total = 0;
    for (int b = bin - 1; b <= bin + 1; ++b)
        if (b >= 0 && b < 4) {
            for (int j = in [12 + b]; j < in[13 + b]; ++j) {
                int diff = x - in[j];
                if (diff >= -3 && diff <= 3)
                    total += in[6 + j];
            }
        }
    out[x] = total;
}
int main() {
    int source[17]{}, result[16]{};
    int *input = nullptr, *output = nullptr;
    int v[17] = {1, 3, 7, 8, 14, 15, 5, -2, 6, 4, 7, -3, 0, 2, 3, 4, 6};
    for (int i = 0; i < 17; ++i)
        source[i] = v[i];
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    for (int x = 0; x < 16; ++x) {
        int ref = 0;
        for (int j = 0; j < 6; ++j)
            if (abs(x - source[j]) <= 3)
                ref += source[6 + j];
        assert(result[x] == ref);
    }
    check(cudaFree(input));
    check(cudaFree(output));
}
