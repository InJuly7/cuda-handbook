/* demo-meta
{
  "id": "sm80.combination.sorting.fp16_rounding_boundary",
  "title": "Exact FP16 bin boundary in FP32",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "The midpoint between neighboring FP16 values rounds to the even significand; an odd accepted endpoint requires advancing one FP32 ULP."
  ],
  "prerequisites": [
    "sm80.combination.sorting.fp16_coarse_key"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void fp16_rounding_boundary_kernel(unsigned* out) {
    int i = threadIdx.x;
    unsigned short accepted = 0x3c01u + (i % 2);
    float a = __half2float(__ushort_as_half(accepted)), b = __half2float(__ushort_as_half(accepted - 1));
    float midpoint = (a + b) * .5f;
    // 中点按 nearest-even 选择偶数端点, 奇数目标需要取中点上方的下一个 FP32 值.
    float boundary = accepted & 1 ? nextafterf(midpoint, INFINITY) : midpoint;
    out[2 * i] = __half_as_ushort(__float2half_rn(boundary));
    out[2 * i + 1] = __half_as_ushort(__float2half_rn(nextafterf(boundary, -INFINITY)));
}
int main() {
    unsigned host[64]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fp16_rounding_boundary_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return unsigned(0x3c01 + i / 2 % 2 - (i % 2)); });

    CUDA_CHECK(cudaFree(device));
}
