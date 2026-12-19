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

__global__ void demo(int* out) {
    float huge = 0x1p24f;
    float serial = __fadd_rn(__fadd_rn(huge, 1.0f), 1.0f);
    float grouped = __fadd_rn(huge, __fadd_rn(1.0f, 1.0f));
    out[threadIdx.x] = serial == huge && grouped == huge + 2.0f;
}
int main() {
    int host[32]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i)
        assert(host[i] == 1);
    check(cudaFree(device));
}
