/* demo-meta
{
  "id": "sm80.cuda.synchronization.syncthreads",
  "title": "Block synchronization",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__syncthreads"
  ],
  "variants": [],
  "knowledge_points": [
    "All block threads reach the barrier before reading other threads' shared-memory writes."
  ],
  "prerequisites": [
    "sm80.cuda.memory.shared_memory"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "warp_reason": "Two warps exchange shared data."
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void syncthreads_kernel(const int* in, int* out) {
    __shared__ int s[64];
    s[threadIdx.x] = in[threadIdx.x];
    // block 内所有线程到达 barrier 后, 才读取其他线程写入 shared memory 的数据.
    __syncthreads();
    // T0 读取 T32 写入的 s[32], 得到 32.
    // T32 读取 T0 写入的 s[0], 得到 0.
    out[threadIdx.x] = s[(threadIdx.x + 32) % 64];
}

int main() {
    int* device = nullptr;
    int host[64]{};
    int host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    syncthreads_kernel<<<1, 64>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i + 32) % 64; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
