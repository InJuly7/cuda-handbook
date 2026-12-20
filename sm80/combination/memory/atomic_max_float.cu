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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// 按照浮点数比较大小, 使用整数位模式的 CAS 循环重试并发更新.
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
    CUDA_CHECK(cudaMalloc(&p, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(p, &input, sizeof(input), cudaMemcpyHostToDevice));
    atomic_max_float_kernel<<<1, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&output, p, sizeof(output), cudaMemcpyDeviceToHost));
    verify::require(output == 15);
    CUDA_CHECK(cudaFree(p));
}
