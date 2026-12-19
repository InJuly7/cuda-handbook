/* demo-meta
{
  "id": "sm90.cuda.numeric.fp8_conversion",
  "title": "FP8 conversion",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "__nv_fp8_e4m3",
    "__nv_fp8_e5m2"
  ],
  "variants": [],
  "knowledge_points": [
    "Finite exactly representable numbers survive E4M3 and E5M2 conversions."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.half_conversion"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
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
#include <cuda_fp8.h>


__global__ void demo(int* out) {
    __nv_fp8_e4m3 a(1.5f);
    __nv_fp8_e5m2 b(2.0f);
    out[threadIdx.x] = float(a) == 1.5f && float(b) == 2.0f;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i) {
        assert(host[i] == 1);
    }
    check(cudaFree(device));
}
