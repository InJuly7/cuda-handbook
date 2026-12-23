/* demo-meta
{
  "id": "sm80.combination.memory.lamport_triple_buffer",
  "title": "Lamport three-buffer rotation",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Current and dirty buffer slots rotate modulo three, clearing only the retired slot while preserving in-flight values."
  ],
  "prerequisites": [
    "sm80.combination.synchronization.lamport_sentinel"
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

__global__ void lamport_triple_buffer_kernel(const int* in, int* out) {
    __shared__ int buffers[3][32];
    int lane = threadIdx.x;
    for (int j = 0; j < 3; ++j) buffers[j][lane] = -1;
    int current = 0, dirty = 2;
    for (int step = 0; step < 5; ++step) {
        buffers[current][lane] = in[step * 32 + lane];
        buffers[dirty][lane] = -1;
        __syncwarp();
        // 将当前 slot 标记为待清理, 并在三个 slot 之间循环切换.
        dirty = current;
        current = (current + 1) % 3;
    }
    for (int j = 0; j < 3; ++j) out[32 * j + lane] = buffers[j][lane];
}
int main() {
    int host[96]{}, *device = nullptr;
    int host_in[160];
    for (int i = 0; i < 160; ++i) host_in[i] = i / 32 * 100 + i % 32;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    lamport_triple_buffer_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i / 32 == 1 ? 400 + i % 32 : -1; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
