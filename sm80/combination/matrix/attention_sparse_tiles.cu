/* demo-meta
{
  "id": "sm80.combination.matrix.attention_sparse_tiles",
  "title": "Block-sparse attention tile compaction",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A ballot and population count compact active tiles into an ordered per-query list."
  ],
  "prerequisites": [
    "sm80.combination.warp.warp_compaction"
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

__global__ void attention_sparse_tiles_kernel(const int* in, int* out) {
    int i = threadIdx.x;
    bool active = in[i];
    unsigned mask = __ballot_sync(0xffffffff, active);
    if (active) {
        unsigned prior = (1u << i) - 1;
        // 统计索引小于 i 的活跃 tile 数量, 得到 i 在有序紧凑列表中的位置.
        out[__popc(mask & prior)] = i;
    }
    if (i == 0) out[31] = __popc(mask);
}
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i % 5 == 0 || i % 7 == 0;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    attention_sparse_tiles_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    int count = 0;
    for (int i = 0; i < 32; ++i)
        if (i % 5 == 0 || i % 7 == 0) {
            verify::require(host[count++] == i);
        }
    verify::require(host[31] == count);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
