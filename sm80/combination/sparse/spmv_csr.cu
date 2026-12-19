/* demo-meta
{
  "id": "sm80.combination.sparse.spmv_csr",
  "title": "CSR sparse matrix-vector multiply",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sparse",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "CSR row offsets delimit contiguous nonzeros, so one lane accumulates one row and empty rows produce zero."
  ],
  "prerequisites": [
    "sm80.combination.sparse.spmv_coo",
    "sm80.cuda.memory.thread_private"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    329,
    331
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
    int r = threadIdx.x;
    if (r >= 5)
        return;
    int sum = 0;
    for (int k = in [5 + r]; k < in[6 + r]; ++k)
        sum += in[18 + k] * in[in[11 + k]];
    out[r] = sum;
}
int main() {
    int source[25]{}, result[5]{};
    int *input = nullptr, *output = nullptr;
    int v[25] = {1, 2, 3, 4, 5, 0, 2, 2, 3, 6, 7, 1, 4, 0, 1, 2, 4, 2, 2, 2, 8, 3, 1, 4, 5};
    for (int i = 0; i < 25; ++i)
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
