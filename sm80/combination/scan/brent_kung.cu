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
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void brent_kung_kernel(const int* in, int* out) {
    __shared__ int s[32];
    int t = threadIdx.x;
    s[t] = in[t];
    __syncthreads();
    // Upsweep 逐步扩大 stride, 累加子树的部分和.
    for (int stride = 1; stride < 32; stride *= 2) {
        int j = (t + 1) * 2 * stride - 1;
        if (j < 32) s[j] += s[j - stride];
        __syncthreads();
    }
    // 按相反的 stride 顺序向剩余节点传播前缀和.
    for (int stride = 8; stride > 0; stride /= 2) {
        int j = (t + 1) * 2 * stride - 1;
        if (j + stride < 32) s[j + stride] += s[j];
        __syncthreads();
    }
    out[t] = s[t];
}
int main() {
    int source[32]{}, result[32]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 32; ++i) source[i] = i % 5 - 2;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    brent_kung_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int ref = 0;
    verify::generated(result, [&](int i) { return ref += source[i]; });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
