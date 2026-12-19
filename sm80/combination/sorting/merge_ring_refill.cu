/* demo-meta
{
  "id": "sm80.combination.sorting.merge_ring_refill",
  "title": "Circular merge with retained inputs",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Two bounded shared ring buffers retain unconsumed input records across chunks; only the newly opened tail slots are refilled."
  ],
  "prerequisites": [
    "sm80.combination.sorting.merge_ring_buffer"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    297,
    303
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
    __shared__ int a[8], b[8], head_a, head_b, tail_a, tail_b;
    int t = threadIdx.x;
    if (t == 0)
        head_a = head_b = tail_a = tail_b = 0;
    __syncwarp();
    for (int start = 0; start < 29; start += 4) {
        int limit_a = head_a + 8, limit_b = head_b + 8;
        if (limit_a > 15)
            limit_a = 15;
        if (limit_b > 14)
            limit_b = 14;
        for (int pos = tail_a + t; pos < limit_a; pos += 32)
            a[pos % 8] = in[pos];
        for (int pos = tail_b + t; pos < limit_b; pos += 32)
            b[pos % 8] = in[15 + pos];
        __syncwarp();
        if (t == 0) {
            tail_a = limit_a;
            tail_b = limit_b;
        }
        int i = head_a, j = head_b, count = (29 - start < 4) ? 29 - start : 4;
        for (int rank = 0; rank < count; ++rank) {
            bool choose_a = j == 14 || (i < 15 && a[i % 8] <= b[j % 8]);
            int selected = choose_a ? i++ : 15 + j++;
            if (t == rank)
                out[start + rank] = selected;
        }
        __syncwarp();
        if (t == 0) {
            head_a = i;
            head_b = j;
        }
        __syncwarp();
    }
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
