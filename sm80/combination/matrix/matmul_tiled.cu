/* demo-meta
{
  "id": "sm80.combination.matrix.matmul_tiled",
  "title": "Shared-memory tiled matrix multiplication",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Both operands are staged once per tile; all threads participate in barriers while invalid loads are zero filled."
  ],
  "prerequisites": [
    "sm80.combination.matrix.matmul_naive",
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    126,
    140
  ]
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

__global__ void matmul_tiled_kernel(const int* in, int* out) {
    // A 为 5x9, B 为 9x7, C 为 5x7. 每个 4x4 block 计算 C 中的一个 4x4 tile.
    // a 和 b 各缓存 4x4 个 int, 每个线程负责加载两个输入 tile 中各一个元素.
    __shared__ int a[4][4], b[4][4];
    // x,y 是 block 内列/行坐标.
    int x = threadIdx.x, y = threadIdx.y;
    int sum = 0;
    // K=9 按 4 切分, tile 依次取 0, 4, 8, 对应 K 范围 [0,3], [4,7], [8,11].
    for (int tile = 0; tile < 9; tile += 4) {
        // 线程 (x,y) 分别将 A 和 B 的一个元素加载到 a[y][x] 和 b[y][x].
        // block(0,0), tile=0 时, thread(1,0) 加载 A[0,1]=1 和 B[0,1]=4.
        // 当 tile=8 时只剩一个有效 K 元素, K>=9 的 shared memory 元素补 0.
        int ld_gmem_A_r = blockIdx.y * 4 + y;
        int ld_gmem_A_c = tile + x;
        int st_smem_A_r = y;
        int st_smem_A_c = x;
        a[st_smem_A_r][st_smem_A_c] = (ld_gmem_A_r < 5 && ld_gmem_A_c < 9) ? in[ld_gmem_A_r * 9 + ld_gmem_A_c] : 0;
        int ld_gmem_B_r = tile + y;
        int ld_gmem_B_c = blockIdx.x * 4 + x;
        int st_smem_B_r = y;
        int st_smem_B_c = x;
        b[st_smem_B_r][st_smem_B_c] = (ld_gmem_B_r < 9 && ld_gmem_B_c < 7) ? in[45 + ld_gmem_B_r * 7 + ld_gmem_B_c] : 0;
        // 所有 16 个线程协作完成加载, 再开始读取 a 和 b. 无效输出线程仍必须参与同步.
        __syncthreads();
        // 每个线程从 shared memory 读取 a 的第 y 行和 b 的第 x 列, 对 4 个 k 累加乘积.
        // block(0,0) 的 thread(0,0) 三轮部分和依次为 -6, -14, 2, 最终 C[0,0]=-18.
        for (int k = 0; k < 4; ++k) {
            int ld_smem_A_r = y;
            int ld_smem_A_c = k;
            int ld_smem_B_r = k;
            int ld_smem_B_c = x;
            sum += a[ld_smem_A_r][ld_smem_A_c] * b[ld_smem_B_r][ld_smem_B_c];
        }
        // 全部线程读完当前 tile 后才能覆盖 shared memory 加载下一轮, 防止读写竞争.
        __syncthreads();
    }
    // 边缘 block 也参与全部计算和同步, 只有有效的 C 行列才写入 global memory.
    int st_gmem_C_r = blockIdx.y * 4 + y;
    int st_gmem_C_c = blockIdx.x * 4 + x;
    if (st_gmem_C_r < 5 && st_gmem_C_c < 7) out[st_gmem_C_r * 7 + st_gmem_C_c] = sum;
}
int main() {
    int source[108]{}, result[35]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 108; ++i) source[i] = (i * 7) % 13 - 6;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    matmul_tiled_kernel<<<dim3(2, 2), dim3(4, 4)>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::check_indices(5, 7, [&](int r, int c) {
        int ref = 0;
        for (int k = 0; k < 9; ++k) ref += source[r * 9 + k] * source[45 + k * 7 + c];
        return result[r * 7 + c] == ref;
    });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
