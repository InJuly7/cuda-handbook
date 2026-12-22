/* demo-meta
{
  "id": "sm80.combination.memory.transpose_tiled",
  "title": "Coalesced tiled transpose",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A padded shared tile changes row-major loads into row-major stores after transposition, including partial tiles."
  ],
  "prerequisites": [
    "sm80.combination.matrix.matmul_tiled"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    146,
    154
  ],
  "warp_reason": "A 64-thread tile demonstrates access reordering across warps."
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

__global__ void transpose_tiled_kernel(const int* in, int* out) {
    // 输入矩阵为 11 行 13 列, 输出矩阵为 13 行 11 列, 每块处理 8x8 的 tile.
    // shared memory 有 32 个 bank, int 占 4 字节. tile[8][9] 将每行跨度从 8 增至 9 个 int.
    // 转置读取 tile[x][y] 时, padding 改变相邻行的 bank 编号分布, 减少 bank conflict.
    __shared__ int tile[8][9];
    // 每个线程将输入矩阵 A 的一个元素写到 shared memory 中的对应位置.
    int ld_gmem_A_r = blockIdx.y * 8 + threadIdx.y;
    int ld_gmem_A_c = blockIdx.x * 8 + threadIdx.x;
    int st_smem_A_r = threadIdx.y;
    int st_smem_A_c = threadIdx.x;
    if (ld_gmem_A_c < 13 && ld_gmem_A_r < 11) tile[st_smem_A_r][st_smem_A_c] = in[ld_gmem_A_r * 13 + ld_gmem_A_c];
    // 等待当前 block 所有有效 global memory 元素写入 shared memory, 然后才能交换行列读取.
    __syncthreads();
    // 输入 block (bx,by) 对应输出 block (by,bx), 输出列使用原 blockIdx.y, 输出行使用原 blockIdx.x.
    // tile[原行][原列] 改为 tile[threadIdx.x][threadIdx.y], 保持相邻线程沿输出行连续写入.
    int ld_smem_A_r = threadIdx.x;
    int ld_smem_A_c = threadIdx.y;
    int st_gmem_O_r = blockIdx.x * 8 + threadIdx.y;
    int st_gmem_O_c = blockIdx.y * 8 + threadIdx.x;
    // block(0,0) 的 thread(2,1) 加载 in[1*13+2]=36 到 tile[1][2].
    // thread(1,2) 读 tile[1][2]=36, 写到 out[2*11+1]=36, 完成 input[1,2] -> output[2,1].
    // 输出边界为 13 行 11 列, 边缘 tile 中未加载的元素不会被读取.
    if (st_gmem_O_c < 11 && st_gmem_O_r < 13) out[st_gmem_O_r * 11 + st_gmem_O_c] = tile[ld_smem_A_r][ld_smem_A_c];
}
int main() {
    int source[143]{}, result[143]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 143; ++i) source[i] = i * 3 - 9;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    transpose_tiled_kernel<<<dim3(2, 2), dim3(8, 8)>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::check_indices(11, 13, [&](int y, int x) { return result[x * 11 + y] == source[y * 13 + x]; });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
