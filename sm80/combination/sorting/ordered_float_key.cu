/* demo-meta
{
  "id": "sm80.combination.sorting.ordered_float_key",
  "title": "Ordered FP32 radix keys",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "IEEE float bit encodings become descending integer keys across negative values, signed zero and positive values."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.bitcast"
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void ordered_float_key_kernel(const float* in, unsigned* out) {
    int i = threadIdx.x;
    float x = in[i];
    unsigned b = __float_as_uint(x);
    // 保留负数位模式并对正数的大小位取反, 得到按浮点值降序排列的整数 key.
    out[i] = (b & 0x80000000u) ? b : (~b & 0x7fffffffu);
}
int main() {
    unsigned host[32]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i == 15 ? -0.f : float(i - 16);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    ordered_float_key_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(31, [&](int i) { return host[i] > host[i + 1]; });
    verify::require(host[15] == 0x80000000u && host[16] == 0x7fffffffu);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
