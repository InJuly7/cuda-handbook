/* demo-meta
{
  "id": "sm80.combination.sorting.fp16_coarse_key",
  "title": "Coarse top-K bins from FP16",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "FP16 rounding followed by sign ordering and a high-bit bin projection coalesces nearby scores while preserving descending bin order."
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
#include <cuda_fp16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void fp16_coarse_key_kernel(const float* in, unsigned* out) {
    int i = threadIdx.x;
    float x = in[i];
    unsigned b = __half_as_ushort(__float2half_rn(x));
    unsigned ordered = b & 0x8000u ? b : (~b & 0x7fffu);
    // 进行 FP16 舍入和降序位模式转换后, 丢弃 key 的低 5 位得到粗粒度 bin.
    out[i] = ordered >> 5;
}
int main() {
    unsigned host[32]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float(i - 16) * .125f;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fp16_coarse_key_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(31, [&](int i) { return host[i] >= host[i + 1]; });
    verify::require(host[0] > host[31] && host[16] == 1023);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
