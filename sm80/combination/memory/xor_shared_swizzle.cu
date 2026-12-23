/* demo-meta
{
  "id": "sm80.combination.memory.xor_shared_swizzle",
  "title": "XOR swizzle for shared-memory tiles",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A column-wise shared-memory store with a 32-word stride has a 32-way bank conflict; a row-dependent XOR maps the same logical elements to 32 distinct banks and preserves their order."
  ],
  "prerequisites": [
    "sm80.combination.memory.transpose_tiled"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html",
    "https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks"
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

template <bool Swizzle>
__global__ void xor_shared_swizzle_kernel(const int* in, int* out) {
    // 每行 32 个 int, stride=128 B. 128 B 对齐保证 tile[0][0] 位于 Bank 0.
    __shared__ __align__(128) int tile[32][32];
    int lane = threadIdx.x;
    // T0~T31 连续读取 in[0..31], 共 128 B, SM80 上合并为 4 个 32 B sector.
    int value = in[lane];
    // 32 个 lane 写入 32x32 tile 的逻辑第 0 列: r=lane, c=0.
    // 普通布局: 物理列 c;
    // XOR 布局: 物理列 c^r, 同一行内可逆.
    // bank = (addr / 4) % 32 = (r * 32 + physical_c) % 32, 每个 int 占一个 4 B bank word.
    // 普通布局: T0 写 tile[0][0], T1 写 tile[1][0], ..., T31 写 tile[31][0].
    // XOR 布局: T0 写 tile[0][0], T1 写 tile[1][1], ..., T31 写 tile[31][31].
    //
    // 写入 bank 图 (B 表示 Bank):
    // thread:   T00 T01 T02 T03 T04 T05 T06 T07
    // 普通:     B00 B00 B00 B00 B00 B00 B00 B00
    // XOR:      B00 B01 B02 B03 B04 B05 B06 B07
    // thread:   T08 T09 T10 T11 T12 T13 T14 T15
    // 普通:     B00 B00 B00 B00 B00 B00 B00 B00
    // XOR:      B08 B09 B10 B11 B12 B13 B14 B15
    // thread:   T16 T17 T18 T19 T20 T21 T22 T23
    // 普通:     B00 B00 B00 B00 B00 B00 B00 B00
    // XOR:      B16 B17 B18 B19 B20 B21 B22 B23
    // thread:   T24 T25 T26 T27 T28 T29 T30 T31
    // 普通:     B00 B00 B00 B00 B00 B00 B00 B00
    // XOR:      B24 B25 B26 B27 B28 B29 B30 B31
    // 普通布局向同一 bank 的 32 个不同地址写入, 一次 warp store 请求被串行化为 32 个 wavefront.
    // XOR 布局的 32 个地址分别位于不同 bank, 只需 1 个 wavefront.
    int logical_c = 0;
    int st_smem_A_r = lane;
    int st_smem_A_c = Swizzle ? (logical_c ^ st_smem_A_r) : logical_c;
    tile[st_smem_A_r][st_smem_A_c] = value;
    // 每个 lane 读取相邻 lane 写入的元素并写回对应逻辑位置, 确保实际发生 shared 访存.
    __syncwarp();
    int ld_smem_A_r = lane ^ 1;
    int ld_smem_A_c = Swizzle ? (logical_c ^ ld_smem_A_r) : logical_c;
    int st_gmem_O_r = ld_smem_A_r;
    out[st_gmem_O_r] = tile[ld_smem_A_r][ld_smem_A_c];
}
int main() {
    int host[64]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    xor_shared_swizzle_kernel<false><<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    xor_shared_swizzle_kernel<true><<<1, 32>>>(device_in, device + 32);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::equal(host, host_in, 32);
    verify::equal(host + 32, host_in, 32);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
