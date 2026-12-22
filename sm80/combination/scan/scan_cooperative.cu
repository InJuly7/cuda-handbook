/* demo-meta
{
  "id": "sm80.combination.scan.scan_cooperative",
  "title": "Single-launch cooperative scan",
  "stage": "sm80",
  "kind": "combination",
  "topic": "scan",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Block scans publish totals to global memory; a grid barrier allows all blocks to add prefix offsets without unsafe scheduling assumptions."
  ],
  "prerequisites": [
    "sm80.combination.scan.scan_hierarchical",
    "sm80.cuda.synchronization.cooperative_grid"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    272,
    275
  ],
  "warp_reason": "Four cooperative blocks contribute one prefix each."
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cooperative_groups.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

namespace cg = cooperative_groups;
__global__ void scan_cooperative_kernel(const int* in, int* out, int* totals) {
    // this_grid() 返回整个 cooperative grid 的线程组, grid.sync() 同步所有 block.
    auto grid = cg::this_grid();
    int t = threadIdx.x, i = blockIdx.x * 32 + t, sum = i < 101 ? in[i] : 0;
    for (int stride = 1; stride < 32; stride *= 2) {
        int p = __shfl_up_sync(0xffffffff, sum, stride);
        if (t >= stride) sum += p;
    }
    if (t == 31) totals[blockIdx.x] = sum;
    // 所有 block 发布局部总和后, 各 block 才能向本地前缀和累加前面 block 的总和.
    grid.sync();
    for (int j = 0; j < int(blockIdx.x); ++j) sum += totals[j];
    if (i < 101) out[i] = sum;
}
int main() {
    int source[101], result[101], *in = nullptr, *out = nullptr, *totals = nullptr;
    for (int i = 0; i < 101; ++i) source[i] = (i * 3) % 8 - 2;
    CUDA_CHECK(cudaMalloc(&in, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&out, sizeof(result)));
    CUDA_CHECK(cudaMalloc(&totals, 4 * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(in, source, sizeof(source), cudaMemcpyHostToDevice));
    void* args[] = {&in, &out, &totals};
    // cooperative launch 的参数依次为 kernel, grid 维度, block 维度, 参数地址数组, 动态 shared 字节数和 stream.
    // 要求设备支持 cooperative launch 且所有 block 能同时驻留, 本例为 4 个单 warp block.
    CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(scan_cooperative_kernel), dim3(4), dim3(32), args, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, out, sizeof(result), cudaMemcpyDeviceToHost));
    int sum = 0;
    verify::generated(result, [&](int i) { return sum += source[i]; });
    CUDA_CHECK(cudaFree(in));
    CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(totals));
}
