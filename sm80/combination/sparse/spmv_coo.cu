/* demo-meta
{
  "id": "sm80.combination.sparse.spmv_coo",
  "title": "COO sparse matrix-vector multiply",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sparse",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each nonzero produces a contribution; atomic addition combines nonzeros targeting the same row."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    324,
    328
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
    if (t < 7)
        atomicAdd(out + in[5 + t], in[19 + t] * in[in[12 + t]]);
}
int main() {
    int source[26]{}, result[5]{};
    int *input = nullptr, *output = nullptr;
    int v[26] = {1, 2, 3, 4, 5, 0, 0, 2, 3, 3, 3, 4, 1, 4, 0, 1, 2, 4, 2, 2, 2, 8, 3, 1, 4, 5};
    for (int i = 0; i < 26; ++i)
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
