/* demo-meta
{
  "id": "sm80.combination.sorting.stem_radix_budget",
  "title": "BF16 radix selection by count",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "An MSB-first bit probe retains a threshold bit whenever at least K finite ordered values meet it."
  ],
  "prerequisites": [
    "sm80.combination.numeric.bf16_ordered_threshold",
    "sm80.cuda.numeric.popc"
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
#include <cuda_bf16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void stem_radix_budget_kernel(const float* in, int* out) {
    int lane = threadIdx.x;
    float x = in[lane];
    unsigned b = __bfloat16_as_ushort(__float2bfloat16(x));
    unsigned key = b & 0x8000u ? (~b & 0xffffu) : (b ^ 0x8000u);
    unsigned threshold = 0;
    for (int bit = 15; bit >= 0; --bit) {
        // 从最高位开始尝试设置阈值 bit, 如果仍有至少 7 个 key 达到阈值则保留该 bit.
        unsigned probe = threshold | (1u << bit);
        if (__popc(__ballot_sync(0xffffffff, key >= probe)) >= 7) threshold = probe;
    }
    out[lane] = key >= threshold;
}
int main() {
    int host[32]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float((i * 7) % 32 - 16);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    stem_radix_budget_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return (i * 7) % 32 >= 25 ? 1 : 0; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
