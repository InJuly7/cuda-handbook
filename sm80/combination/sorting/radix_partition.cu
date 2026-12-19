/* demo-meta
{
  "id": "sm80.combination.sorting.radix_partition",
  "title": "Stable radix bit partition",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Ballot and popcount compute a stable destination rank within zero and one buckets, without atomics."
  ],
  "prerequisites": [
    "sm80.cuda.warp.ballot_sync",
    "sm80.cuda.numeric.popc",
    "sm80.combination.scan.scan_exclusive"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    308,
    311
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
#include <algorithm>

__global__ void demo(const int* in, int* out) {
    unsigned t = threadIdx.x;
    bool bit = in[t] & 1;
    unsigned ones = __ballot_sync(0xffffffff, bit), before = (1u << t) - 1;
    unsigned zeros_before = __popc(~ones & before);
    unsigned rank = bit ? 32 - __popc(ones) + __popc(ones & before) : zeros_before;
    out[rank] = t;
}
int main() {
    int source[32]{}, result[32]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 32; ++i)
        source[i] = (i * 17 + 11) % 23;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int index[32];
    for (int i = 0; i < 32; ++i)
        index[i] = i;
    std::stable_sort(index, index + 32, [&](int a, int b) { return (source[a] & 1) < (source[b] & 1); });
    for (int i = 0; i < 32; ++i)
        assert(result[i] == index[i]);
    check(cudaFree(input));
    check(cudaFree(output));
}
