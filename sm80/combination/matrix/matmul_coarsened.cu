/* demo-meta
{
  "id": "sm80.combination.matrix.matmul_coarsened",
  "title": "Thread-coarsened matrix multiplication",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each thread keeps two accumulators for adjacent output tiles, reusing an A tile across both."
  ],
  "prerequisites": [
    "sm80.combination.matrix.matmul_tiled",
    "sm80.cuda.memory.thread_private"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    160,
    163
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

__global__ void matmul_coarsened_kernel(const int* in, int* out) {
    // A 为 5x9, B 为 9x7, C 为 5x7.
    // 每个 4x4 block 负责 C 的 4 行和最多 8 列.
    // a 缓存 4x4 个元素, b 缓存 4x8 个元素, 二者在一轮中共享同一个 K 范围.
    __shared__ int a[4][4], b[4][8];
    int x = threadIdx.x, y = threadIdx.y;
    // 每个线程负责 C 中同一行的第 x 列和第 x+4 列, accum[0/1] 是两列独立的局部累加器.
    // thread(0,0) 负责列 0 和 4, thread(1,0) 负责列 1 和 5, 两者分别复用自己的 A 行.
    int accum[2] = {0, 0};
    // k0=0,4,8, 分三轮加载 K 维 tile, 最后一轮对 K>=9 的元素补 0.
    for (int k0 = 0; k0 < 9; k0 += 4) {
        // 每个线程加载一个 A 元素到 a[y][x].
        int ld_gmem_A_r = blockIdx.y * 4 + y;
        int ld_gmem_A_c = k0 + x;
        int st_smem_A_r = y;
        int st_smem_A_c = x;
        a[st_smem_A_r][st_smem_A_c] = (ld_gmem_A_r < 5 && ld_gmem_A_c < 9) ? in[ld_gmem_A_r * 9 + ld_gmem_A_c] : 0;
        for (int j = 0; j < 2; ++j) {
            // j=0,1 时分别加载 B 的第 x 列和第 x+4 列.
            int ld_gmem_B_r = k0 + y;
            int ld_gmem_B_c = x + 4 * j;
            int st_smem_B_r = y;
            int st_smem_B_c = ld_gmem_B_c;
            b[st_smem_B_r][st_smem_B_c] = (ld_gmem_B_r < 9 && ld_gmem_B_c < 7) ? in[45 + ld_gmem_B_r * 7 + ld_gmem_B_c] : 0;
        }
        // 等待整个 block 加载完 a 的 16 个和 b 的 32 个元素后再计算.
        __syncthreads();
        // 对每个 k, 同一个 a[y][k] 可用于 accum[0] 和 accum[1] 的乘加, 提高 A 数据复用率.
        // block 0 的 thread(0,0) 三轮部分和 (列 0, 列 4): (-6,-22), (-14,25), (2,-2).
        for (int k = 0; k < 4; ++k) {
            int ld_smem_A_r = y;
            int ld_smem_A_c = k;
            int ld_smem_B_r = k;
            for (int j = 0; j < 2; ++j) {
                int ld_smem_B_c = x + 4 * j;
                accum[j] += a[ld_smem_A_r][ld_smem_A_c] * b[ld_smem_B_r][ld_smem_B_c];
            }
        }
        // 等待所有线程完成本轮 shared memory 读取, 才能进入下一轮加载.
        __syncthreads();
    }
    // block 0 的 thread(0,0) 最终写入 C[0,0]=-18 和 C[0,4]=1.
    // x=3 的线程第二列为 7, 超过 C 的有效列 0~6, 因此只写入第一列对应的结果.
    int st_gmem_C_r = blockIdx.y * 4 + y;
    for (int j = 0; j < 2; ++j) {
        int st_gmem_C_c = x + 4 * j;
        if (st_gmem_C_r < 5 && st_gmem_C_c < 7) out[st_gmem_C_r * 7 + st_gmem_C_c] = accum[j];
    }
}
int main() {
    int source[108]{}, result[35]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 108; ++i) source[i] = (i * 7) % 13 - 6;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    matmul_coarsened_kernel<<<dim3(1, 2), dim3(4, 4)>>>(input, output);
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
