/* demo-meta
{
  "id": "sm80.cuda.numeric.half_max",
  "title": "half max",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__hmax"
  ],
  "variants": [],
  "knowledge_points": [
    "Half maximum selects the larger finite operand."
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
    out[threadIdx.x] = __half2float(__hmax(__float2half(1.5f), __float2half(2.0f)));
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
        assert(host[i] == 2.0f);
    }
    check(cudaFree(device));
}
