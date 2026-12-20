/* demo-meta
{
  "id": "sm80.combination.numeric.fp_order",
  "title": "Floating-point addition order",
  "stage": "sm80",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Changing association alters the rounding error; pairwise summation can preserve terms that sequential accumulation loses."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.rounding_modes",
    "sm80.combination.reduction.block_reduction"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ],
  "pmpp_pdf_pages": [
    533,
    534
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

__global__ void fp_order_kernel(int* out) {
    float huge = 0x1p24f;
    // 对 2^24 连续加两次 1 会丢失增量, 先将两个 1 相加可保留增量 2.
    float serial = __fadd_rn(__fadd_rn(huge, 1.0f), 1.0f);
    float grouped = __fadd_rn(huge, __fadd_rn(1.0f, 1.0f));
    out[threadIdx.x] = serial == huge && grouped == huge + 2.0f;
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    fp_order_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
