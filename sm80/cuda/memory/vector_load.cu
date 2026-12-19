/* demo-meta
{
  "id": "sm80.cuda.memory.vector_load",
  "title": "Vectorized memory access",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "float4",
    "int4"
  ],
  "variants": [],
  "knowledge_points": [
    "Aligned vector loads and stores preserve all four components."
  ],
  "prerequisites": [
    "sm80.cuda.memory.alignment",
    "sm80.cuda.runtime.memcpy"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ]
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

__global__ void vector_load_kernel(const float4* input, float4* output) {
    int i = threadIdx.x;
    float4 v = input[i];
    output[i] = make_float4(v.x + 1, v.y + 1, v.z + 1, v.w + 1);
}
int main() {
    float4 host[32], result[32], *a = nullptr, *b = nullptr;
    for (int i = 0; i < 32; ++i) host[i] = make_float4(i, i + 1, i + 2, i + 3);
    check(cudaMalloc(&a, sizeof(host)));
    check(cudaMalloc(&b, sizeof(host)));
    check(cudaMemcpy(a, host, sizeof(host), cudaMemcpyHostToDevice));
    vector_load_kernel<<<1, 32>>>(a, b);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, b, sizeof(result), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return result[i].x == i + 1 && result[i].y == i + 2 && result[i].z == i + 3 && result[i].w == i + 4; });
    check(cudaFree(a));
    check(cudaFree(b));
}
