/* demo-meta
{
  "id": "sm80.cuda.numeric.rounding_modes",
  "title": "Explicit addition rounding",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__fadd_rn",
    "__fadd_ru",
    "__fadd_rd",
    "__fadd_rz"
  ],
  "variants": [],
  "knowledge_points": [
    "At half an ULP, round-nearest ties to even; round-up reaches the next representable float."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.bitcast"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ],
  "pmpp_pdf_pages": [
    531,
    532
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
    float a = 1.0f, b = 0x1p-24f;
    out[threadIdx.x] = __fadd_rn(a, b) == 1.0f && __fadd_ru(a, b) == 0x1.000002p0f && __fadd_rd(a, b) == 1.0f &&
                       __fadd_rz(a, b) == 1.0f;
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
