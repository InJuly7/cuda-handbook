/* demo-meta
{
  "id": "sm80.cuda.memory.atomic_add_double",
  "title": "Double precision atomic sum",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "atomicAdd(double*)"
  ],
  "variants": [],
  "knowledge_points": [
    "SM80 supports atomic addition for double; exact small integer increments have deterministic final sum."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add",
    "sm80.cuda.numeric.double_precision"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    214,
    514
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

// SM80 的 atomicAdd 支持 double, 传入的增量 1.0 可精确表示.
__global__ void atomic_add_double_kernel(double* out) { atomicAdd(out, 1.0); }
int main() {
    double host[1]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    atomic_add_double_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 32.0);
    CUDA_CHECK(cudaFree(device));
}
