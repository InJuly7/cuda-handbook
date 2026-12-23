/* demo-meta
{
  "id": "sm80.combination.warp.half_warp_max",
  "title": "Half-warp maximum",
  "stage": "sm80",
  "kind": "combination",
  "topic": "warp",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Width 16 partitions the warp into independent reductions; each lane receives its partition maximum."
  ],
  "prerequisites": [
    "sm80.combination.warp.warp_reduce"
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

__global__ void half_warp_max_kernel(const int* in, int* out) {
    int x = in[threadIdx.x];
    // shuffle width 为 16, 将最大值归约限制在各自的半个 warp 内.
    for (int delta = 8; delta > 0; delta /= 2) x = max(x, __shfl_xor_sync(0xffffffff, x, delta, 16));
    out[threadIdx.x] = x;
}
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = (i * 7) % 32;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    half_warp_max_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        int m = 0;
        for (int j = i / 16 * 16; j < i / 16 * 16 + 16; ++j)
            if ((j * 7) % 32 > m) m = (j * 7) % 32;
        return m;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
