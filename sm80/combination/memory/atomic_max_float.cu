/* demo-meta
{
  "id": "sm80.combination.memory.atomic_max_float",
  "title": "Float maximum via CAS",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [
    "atomicMaxFloat"
  ],
  "knowledge_points": [
    "CAS loop implements atomic maximum for finite floating-point values including negatives."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_cas",
    "sm80.cuda.numeric.bitcast"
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

__device__ void atomicMaxFloat(int* address, float value) {
    int old = atomicCAS(address, 0, 0);
    while (__int_as_float(old) < value) {
        int observed = atomicCAS(address, old, __float_as_int(value));
        if (observed == old) return;
        old = observed;
    }
}
__global__ void atomic_max_float_kernel(int* out) { atomicMaxFloat(out, float(int(threadIdx.x) - 16)); }
int main() {
    int* p = nullptr;
    float input = -100, output = 0;
    check(cudaMalloc(&p, sizeof(int)));
    check(cudaMemcpy(p, &input, sizeof(input), cudaMemcpyHostToDevice));
    atomic_max_float_kernel<<<1, 32>>>(p);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(&output, p, sizeof(output), cudaMemcpyDeviceToHost));
    verify::require(output == 15);
    check(cudaFree(p));
}
