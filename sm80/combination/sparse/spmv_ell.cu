/* demo-meta
{
  "id": "sm80.combination.sparse.spmv_ell",
  "title": "ELL sparse matrix-vector multiply",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sparse",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Column-major slot storage lets adjacent rows load adjacent entries; zero padding contributes nothing."
  ],
  "prerequisites": [
    "sm80.combination.sparse.spmv_csr",
    "sm80.combination.memory.transpose_tiled"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    332,
    335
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
    for (int slot = 0; slot < 3; ++slot) {
        int k = slot * 5 + r;
        sum += in[20 + k] * in[in[5 + k]];
    }
    out[r] = sum;
}
int main() {
    int source[35]{}, result[5]{};
    int *input = nullptr, *output = nullptr;
    int v[35] = {1, 2, 3, 4, 5, 1, 0, 0, 1, 2, 4, 0, 0, 2, 0, 0, 0, 0,
                 4, 0, 2, 0, 8, 3, 5, 2, 0, 0, 1, 0, 0, 0, 0, 4, 0};
    for (int i = 0; i < 35; ++i)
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
