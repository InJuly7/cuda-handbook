/* demo-meta
{
  "id": "sm80.combination.scan.brent_kung",
  "title": "Brent-Kung work-efficient inclusive scan",
  "stage": "sm80",
  "kind": "combination",
  "topic": "scan",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Upsweep accumulates partial subtrees; reverse distribution fills prefix sums for other nodes."
  ],
  "prerequisites": [
    "sm80.combination.scan.kogge_stone"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    262,
    267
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
    __shared__ int s[32];
    int t = threadIdx.x;
    s[t] = in[t];
    __syncthreads();
    for (int stride = 1; stride < 32; stride *= 2) {
        int j = (t + 1) * 2 * stride - 1;
        if (j < 32)
            s[j] += s[j - stride];
        __syncthreads();
    }
    for (int stride = 8; stride > 0; stride /= 2) {
        int j = (t + 1) * 2 * stride - 1;
        if (j + stride < 32)
            s[j + stride] += s[j];
        __syncthreads();
    }
    out[t] = s[t];
}
int main() {
    int source[32]{}, result[32]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 32; ++i)
        source[i] = i % 5 - 2;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int ref = 0;
    for (int i = 0; i < 32; ++i) {
        ref += source[i];
        assert(result[i] == ref);
    }
    check(cudaFree(input));
    check(cudaFree(output));
}
