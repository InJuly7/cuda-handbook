/* demo-meta
{
  "id": "sm80.cuda.numeric.half_to_integer",
  "title": "half to integer",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__half2int_rz",
    "__int2half_rn"
  ],
  "variants": [],
  "knowledge_points": [
    "Round toward zero truncates a negative fractional half.",
    "Integer-to-half conversion rounds to nearest; 2 is represented exactly."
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
#include <cuda_fp16.h>


__global__ void demo(float* out) {
    out[threadIdx.x] = float(__half2int_rz(__float2half(-2.75f))) + __half2float(__int2half_rn(2));
}

int main() {
    float* device = nullptr;
    float host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i) {
        assert(host[i] == 0.0f);
    }
    check(cudaFree(device));
}
