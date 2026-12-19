/* demo-meta
{
  "id": "sm80.combination.histogram.histogram_private",
  "title": "histogram private",
  "stage": "sm80",
  "kind": "combination",
  "topic": "histogram",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Block-private shared bins reduce updates to the global histogram; a final atomic merge combines blocks."
  ],
  "prerequisites": [
    "sm80.combination.histogram.histogram_global",
    "sm80.cuda.synchronization.syncthreads",
    "sm80.combination.execution.grid_stride"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    217,
    223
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
    __shared__ int bins[7];
    int t = threadIdx.x;
    if (t < 7)
        bins[t] = 0;
    __syncthreads();
    for (int i = blockIdx.x * 32 + t; i < 103; i += gridDim.x * 32)
        atomicAdd(bins + in[i], 1);
    __syncthreads();
    if (t < 7)
        atomicAdd(out + t, bins[t]);
}
int main() {
    int source[103]{}, result[7]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 103; ++i)
        source[i] = (i / 5 + i % 3) % 7;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<2, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    for (int k = 0; k < 7; ++k) {
        int ref = 0;
        for (int i = 0; i < 103; ++i)
            ref += source[i] == k;
        assert(result[k] == ref);
    }
    check(cudaFree(input));
    check(cudaFree(output));
}
