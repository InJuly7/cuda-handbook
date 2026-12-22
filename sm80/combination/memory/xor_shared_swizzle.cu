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
    int i = threadIdx.x;
    int st_gmem_O_r = i / 8;
    int st_gmem_O_c = i % 8;
    // 按行使用不同 mask 对列索引做 XOR 置换, 连续执行两次相同 XOR 可恢复原索引.
    // 对于 4x8 tile, 各行的列置换 mask 为 0,2,4,6.
    // 例如 r=2,c=1 映射到物理列 1^4=5; 读写使用同一映射, 各行内部仍是一一对应.
    int st_smem_A_r = st_gmem_O_r;
    int st_smem_A_c = st_gmem_O_c ^ (2 * st_smem_A_r);
    tile[st_smem_A_r][st_smem_A_c] = i + 1;
    __syncwarp();
    int ld_smem_A_r = st_gmem_O_r;
    int ld_smem_A_c = st_gmem_O_c ^ (2 * ld_smem_A_r);
    out[st_gmem_O_r * 8 + st_gmem_O_c] = tile[ld_smem_A_r][ld_smem_A_c];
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
