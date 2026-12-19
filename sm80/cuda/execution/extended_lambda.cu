/* demo-meta
{
  "id": "sm80.cuda.execution.extended_lambda",
  "title": "CUDA extended lambda",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "extended device lambda"
  ],
  "variants": [],
  "knowledge_points": [
    "A host-created device lambda captures an integer by value and is passed as a callable to a kernel template."
  ],
  "prerequisites": [
    "sm80.cuda.execution.function_qualifiers"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    511
  ],
  "extended_lambda": true
}
*/

#include <cuda_runtime.h>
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

template <class F>
__global__ void extended_lambda_kernel(int* out, F f) {
    out[threadIdx.x] = f(int(threadIdx.x));
}
int main() {
    int bias = 7, host[32]{}, *p = nullptr;
    check(cudaMalloc(&p, sizeof(host)));
    auto fn = [bias] __device__(int value) { return 2 * value + bias; };
    extended_lambda_kernel<<<1, 32>>>(p, fn);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return 2 * i + 7; });
    check(cudaFree(p));
}
