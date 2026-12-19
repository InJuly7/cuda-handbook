/* demo-meta
{
  "id": "sm80.combination.algorithms.loop_fission",
  "title": "Hoist reusable work across kernels",
  "stage": "sm80",
  "kind": "combination",
  "topic": "algorithms",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Precompute a term independent of the output index in a first kernel, then reuse it from many outputs in a second kernel."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.cosf",
    "sm80.cuda.memory.thread_private",
    "sm80.cuda.runtime.device_synchronize"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/",
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ],
  "pmpp_pdf_pages": [
    406,
    414
  ]
}
*/

#include <cuda_runtime.h>
#include <cmath>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void loop_fission_prepare_kernel(const float* source, float* weights) {
    int k = threadIdx.x;
    weights[k] = source[k] * source[k] + 1;
}
__global__ void loop_fission_accumulate_kernel(const float* source, const float* weights, float* out) {
    int i = threadIdx.x;
    if (i >= 12) return;
    float sum = 0;
    for (int k = 0; k < 32; ++k) sum += weights[k] * __cosf((i + 1) * source[k] * 0.01f);
    out[i] = sum;
}
int main() {
    float source[32], host[12], *in = nullptr, *weights = nullptr, *out = nullptr;
    for (int k = 0; k < 32; ++k) source[k] = float(k - 16) / 8;
    check(cudaMalloc(&in, sizeof(source)));
    check(cudaMalloc(&weights, sizeof(source)));
    check(cudaMalloc(&out, sizeof(host)));
    check(cudaMemcpy(in, source, sizeof(source), cudaMemcpyHostToDevice));
    loop_fission_prepare_kernel<<<1, 32>>>(in, weights);
    check(cudaGetLastError());
    loop_fission_accumulate_kernel<<<1, 32>>>(in, weights, out);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, out, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(12, [&](int i) {
        double ref = 0;
        for (float a : source) ref += (a * a + 1) * std::cos((i + 1) * a * 0.01);
        return std::abs(host[i] - ref) < 0.0001;
    });
    check(cudaFree(in));
    check(cudaFree(weights));
    check(cudaFree(out));
}
