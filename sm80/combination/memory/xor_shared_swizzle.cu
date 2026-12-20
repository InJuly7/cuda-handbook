/* demo-meta
{
  "id": "sm80.combination.memory.xor_shared_swizzle",
  "title": "XOR swizzle for shared-memory tiles",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A row-dependent XOR permutes each tile row bijectively and the inverse restores logical element order."
  ],
  "prerequisites": [
    "sm80.combination.memory.transpose_tiled"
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

__global__ void xor_shared_swizzle_kernel(int* out) {
    __shared__ int tile[4][8];
    int i = threadIdx.x, r = i / 8, col = i % 8;
    // 按行使用不同 mask 对列索引做 XOR 置换, 连续执行两次相同 XOR 可恢复原索引.
    tile[r][col ^ (2 * r)] = i + 1;
    __syncwarp();
    out[i] = tile[r][col ^ (2 * r)];
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    xor_shared_swizzle_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i + 1; });

    CUDA_CHECK(cudaFree(device));
}
