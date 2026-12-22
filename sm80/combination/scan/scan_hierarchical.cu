/* demo-meta
{
  "id": "sm80.combination.scan.scan_hierarchical",
  "title": "Multi-block hierarchical prefix scan",
  "stage": "sm80",
  "kind": "combination",
  "topic": "scan",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each block produces an inclusive scan and a block sum. A second stage scans block totals; a third stage adds offsets."
  ],
  "prerequisites": [
    "sm80.combination.scan.scan_coarsened",
    "sm80.cuda.runtime.device_synchronize"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    269,
    271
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

// 阶段 1: 计算各 block 内的前缀和并写出局部总和.
__global__ void scan_hierarchical_local_scan_kernel(const int* in, int* out, int* totals) {
    int t = threadIdx.x, i = blockIdx.x * 32 + t;
    // 最后一个 block 只有 5 个有效输入, 其余 lane 用加法单位元 0 补齐, 仍参与 shuffle.
    int sum = i < 101 ? in[i] : 0;
    for (int stride = 1; stride < 32; stride *= 2) {
        int p = __shfl_up_sync(0xffffffff, sum, stride);
        if (t >= stride) sum += p;
    }
    if (i < 101) out[i] = sum;
    if (t == 31) totals[blockIdx.x] = sum;
}
// 阶段 2: 对 block 总和进行扫描, 得到累积的 block 边界.
__global__ void scan_hierarchical_totals_scan_kernel(int* totals) {
    int sum = 0;
    for (int i = 0; i < 4; ++i) {
        sum += totals[i];
        totals[i] = sum;
    }
}
// 阶段 3: 将前一个 block 的累积总和加到当前 block 的局部前缀和上.
__global__ void scan_hierarchical_add_offsets_kernel(int* out, const int* totals) {
    int i = blockIdx.x * 32 + threadIdx.x;
    if (i < 101 && blockIdx.x > 0) out[i] += totals[blockIdx.x - 1];
}
int main() {
    int source[101], result[101], *in = nullptr, *out = nullptr, *totals = nullptr;
    for (int i = 0; i < 101; ++i) source[i] = (i * 3) % 8 - 2;
    CUDA_CHECK(cudaMalloc(&in, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&out, sizeof(result)));
    CUDA_CHECK(cudaMalloc(&totals, 4 * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(in, source, sizeof(source), cudaMemcpyHostToDevice));
    // 三个 kernel 提交到同一 stream, 后一个阶段在前一个阶段完成后执行, 因而可跨 block 使用 totals.
    scan_hierarchical_local_scan_kernel<<<4, 32>>>(in, out, totals);
    CUDA_CHECK(cudaGetLastError());
    scan_hierarchical_totals_scan_kernel<<<1, 1>>>(totals);
    CUDA_CHECK(cudaGetLastError());
    scan_hierarchical_add_offsets_kernel<<<4, 32>>>(out, totals);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, out, sizeof(result), cudaMemcpyDeviceToHost));
    int sum = 0;
    verify::generated(result, [&](int i) { return sum += source[i]; });
    CUDA_CHECK(cudaFree(in));
    CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(totals));
}
