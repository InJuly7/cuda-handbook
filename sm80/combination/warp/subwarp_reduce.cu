/* demo-meta
{
  "id": "sm80.combination.warp.subwarp_reduce",
  "title": "Contiguous and strided subwarp reduction",
  "stage": "sm80",
  "kind": "combination",
  "topic": "warp",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "XOR masks 1,2 reduce contiguous groups of four while masks 4,8,16 reduce the eight lanes sharing a residue modulo four."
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

__global__ void subwarp_reduce_kernel(const int* in, int* out) {
    int lane = threadIdx.x;
    int a = in[lane], b = a;
    // XOR mask 1 和 2 改变 lane 的低两位, 对连续四个 lane 进行归约.
    for (int bit = 1; bit <= 2; bit *= 2) a += __shfl_xor_sync(0xffffffff, a, bit);
    // Mask 4, 8 和 16 改变 lane 的高位, 对 lane % 4 相同的线程进行归约.
    for (int bit = 4; bit <= 16; bit *= 2) b += __shfl_xor_sync(0xffffffff, b, bit);
    out[2 * lane] = a;
    out[2 * lane + 1] = b;
}
int main() {
    int host[64]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    subwarp_reduce_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        int lane = i / 2;
        return i % 2 ? 8 * (lane % 4) + 112 : 16 * (lane / 4) + 6;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
