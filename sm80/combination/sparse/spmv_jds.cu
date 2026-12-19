/* demo-meta
{
  "id": "sm80.combination.sparse.spmv_jds",
  "title": "Jagged diagonal sparse multiply",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sparse",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Rows are sorted by nonzero count and packed by diagonal; the permutation restores the original output order."
  ],
  "prerequisites": [
    "sm80.combination.sparse.spmv_ell",
    "sm80.combination.sorting.radix_sort"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    337,
    339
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
    int t = threadIdx.x;
    if (t >= 5)
        return;
    int sum = 0;
    for (int diag = 0; diag < 3; ++diag) {
        int begin = in[10 + diag], end = in[11 + diag];
        if (begin + t < end)
            sum += in[21 + begin + t] * in[in[14 + begin + t]];
    }
    out[in[5 + t]] = sum;
}
int main() {
    int source[28]{}, result[5]{};
    int *input = nullptr, *output = nullptr;
    int v[28] = {1, 2, 3, 4, 5, 3, 0, 2, 4, 1, 0, 4, 6, 7, 1, 1, 0, 2, 2, 4, 4, 3, 2, 8, 5, 1, 2, 4};
    for (int i = 0; i < 28; ++i)
        source[i] = v[i];
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    const int expected[5] = {14, 0, 8, 29, 15};
    for (int r = 0; r < 5; ++r)
        assert(result[r] == expected[r]);
    check(cudaFree(input));
    check(cudaFree(output));
}
