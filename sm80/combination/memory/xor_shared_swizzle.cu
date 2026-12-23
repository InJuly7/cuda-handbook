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

__global__ void xor_shared_swizzle_kernel(const int* in, int* out) {
    __shared__ int tile[4][8];
    int i = threadIdx.x;
    int st_gmem_O_r = i / 8;
    int st_gmem_O_c = i % 8;
    // 将 32 个 lane 对应的 4x8 逻辑矩阵写入 shared memory, 逻辑坐标 r=i/8, c=i%8.
    // swizzle 是按行进行的列地址置换: 物理行仍为 r, 物理列为 c^(2*r).
    // 同一行的 8 个逻辑列映射到物理列的关系如下:
    // 逻辑列 c:          0  1  2  3  4  5  6  7
    // r=0, mask=0b000:  0  1  2  3  4  5  6  7
    // r=1, mask=0b010:  2  3  0  1  6  7  4  5
    // r=2, mask=0b100:  4  5  6  7  0  1  2  3
    // r=3, mask=0b110:  6  7  4  5  2  3  0  1
    // 例如 T17 的逻辑坐标 (2,1), 物理列 1^4=5, 因此将值 18 写入 tile[2][5].
    int st_smem_A_r = st_gmem_O_r;
    int st_smem_A_c = st_gmem_O_c ^ (2 * st_smem_A_r);
    tile[st_smem_A_r][st_smem_A_c] = in[i];
    // shared memory 中从物理列 0 到 7 保存的数值如下 (每行仍包含原来的 8 项):
    // r=0:  1  2  3  4  5  6  7  8
    // r=1: 11 12  9 10 15 16 13 14
    // r=2: 21 22 23 24 17 18 19 20
    // r=3: 31 32 29 30 27 28 25 26
    // 在此让整个 warp 完成写入后再进入读取阶段; 本例每个 lane 只读取自己写的元素.
    __syncwarp();
    int ld_smem_A_r = st_gmem_O_r;
    int ld_smem_A_c = st_gmem_O_c ^ (2 * ld_smem_A_r);
    // 读取时使用相同逻辑->物理地址映射, T17 仍从 tile[2][5] 取出 18, 写回逻辑位置 out[17].
    // XOR 是可逆的一一映射, (c^mask)^mask=c, 因此全局输出恢复为 [1,2,...,32].
    out[st_gmem_O_r * 8 + st_gmem_O_c] = tile[ld_smem_A_r][ld_smem_A_c];
}
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    xor_shared_swizzle_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i + 1; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
