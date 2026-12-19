/* demo-meta
{
  "id": "sm80.combination.sorting.merge_corank",
  "title": "Stable parallel merge using co-rank",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Binary-search co-rank identifies the next item from two sorted arrays; equality favors the left input."
  ],
  "prerequisites": [
    "sm80.combination.execution.predicated_tail"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    281,
    289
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

__device__ int co_rank(int k, const int* a, int m, const int* b, int n) {
    int low = k > n ? k - n : 0, high = k < m ? k : m;
    while (low <= high) {
        int i = (low + high) / 2, j = k - i;
        if (i > 0 && j < n && a[i - 1] > b[j])
            high = i - 1;
        else if (j > 0 && i < m && b[j - 1] >= a[i])
            low = i + 1;
        else
            return i;
    }
    return -1;
}

__global__ void demo(const int* in, int* out) {
    int k = threadIdx.x;
    if (k >= 29)
        return;
    const int* a = in;
    const int* b = in + 15;
    int i = co_rank(k, a, 15, b, 14), j = k - i;
    out[k] = (j == 14 || (i < 15 && a[i] <= b[j])) ? i : 15 + j;
}
int main() {
    int source[29]{}, result[29]{};
    int *input = nullptr, *output = nullptr;
    int a[15] = {0, 1, 1, 3, 4, 4, 8, 10, 11, 13, 15, 16, 18, 20, 23};
    int b[14] = {1, 2, 2, 4, 6, 7, 8, 8, 12, 14, 16, 17, 19, 22};
    for (int i = 0; i < 15; ++i)
        source[i] = a[i];
    for (int i = 0; i < 14; ++i)
        source[15 + i] = b[i];
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int i = 0, j = 0;
    for (int k = 0; k < 29; ++k) {
        int expected = (j == 14 || (i < 15 && source[i] <= source[15 + j])) ? i++ : 15 + j++;
        assert(result[k] == expected);
    }
    check(cudaFree(input));
    check(cudaFree(output));
}
