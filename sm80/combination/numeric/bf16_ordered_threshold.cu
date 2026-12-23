/* demo-meta
{
  "id": "sm80.combination.numeric.bf16_ordered_threshold",
  "title": "BF16 ordered radix threshold",
  "stage": "sm80",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "BF16 bits can be ordered monotonically and scanned to identify a threshold independently of FP32 representation."
  ],
  "prerequisites": [
    "sm80.combination.sorting.ordered_float_key",
    "sm80.cuda.numeric.low_precision_bitcast"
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

__global__ void bf16_ordered_threshold_kernel(const float* in, unsigned* out) {
    int i = threadIdx.x;
    float v = in[i];
    unsigned b = __bfloat16_as_ushort(__float2bfloat16(v));
    // 负数位模式按位取反, 非负数翻转符号位, 得到随数值递增的整数 key.
    out[i] = (b & 0x8000u) ? (~b & 0xffffu) : (b ^ 0x8000u);
}
int main() {
    unsigned host[32]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float(i - 16);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    bf16_ordered_threshold_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(31, [&](int i) { return host[i] < host[i + 1]; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
