/* demo-meta
{
  "id": "sm80.combination.memory.sampling_penalty_mask",
  "title": "Packed repetition-mask update",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Concurrent lanes atomically set selected token bits while unrelated bits remain clear."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_or"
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

__global__ void sampling_penalty_mask_kernel(const int* in, unsigned* out) {
    __shared__ unsigned word[2];
    int t = threadIdx.x;
    if (t < 2) word[t] = 0;
    __syncwarp();
    int token = in[t];
    // token / 32 确定 mask word, token % 32 确定对应的 bit.
    atomicOr(&word[token / 32], 1u << (token % 32));
    __syncwarp();
    if (t < 2) out[t] = word[t];
}
int main() {
    unsigned host[2]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = 2 * i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    sampling_penalty_mask_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0x55555555u);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
