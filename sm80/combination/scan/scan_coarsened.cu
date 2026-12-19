/* demo-meta
{
  "id": "sm80.combination.scan.scan_coarsened",
  "title": "Three-phase coarsened scan",
  "stage": "sm80",
  "kind": "combination",
  "topic": "scan",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Lanes scan local groups, collectively scan group totals, then add the previous group prefix to local results."
  ],
  "prerequisites": [
    "sm80.combination.scan.scan_exclusive",
    "sm80.cuda.memory.thread_private"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    267,
    269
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
    int p[3] = {in[3 * t], 0, 0};
    p[1] = p[0] + in[3 * t + 1];
    p[2] = p[1] + in[3 * t + 2];
    int sum = p[2];
    for (int stride = 1; stride < 32; stride *= 2) {
        int prior = __shfl_up_sync(0xffffffff, sum, stride);
        if (t >= stride)
            sum += prior;
    }
    int offset = sum - p[2];
    for (int j = 0; j < 3; ++j)
        out[t * 3 + j] = offset + p[j];
}
int main() {
    int source[96]{}, result[96]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 96; ++i)
        source[i] = i % 13 - 4;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int sum = 0;
    for (int i = 0; i < 96; ++i) {
        sum += source[i];
        assert(result[i] == sum);
    }
    check(cudaFree(input));
    check(cudaFree(output));
}
