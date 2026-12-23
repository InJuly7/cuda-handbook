/* demo-meta
{
  "id": "sm80.cuda.synchronization.cooperative_grid",
  "title": "Cooperative grid synchronization",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cudaLaunchCooperativeKernel",
    "cooperative_groups::this_grid",
    "grid_group::sync"
  ],
  "variants": [],
  "knowledge_points": [
    "A cooperatively launched grid supports synchronization across blocks, which permits safe read-after-write between block outputs."
  ],
  "prerequisites": [
    "sm80.cuda.synchronization.cooperative_block",
    "sm80.cuda.runtime.occupancy"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    362,
    513
  ],
  "warp_reason": "Two resident blocks exchange global data at a grid barrier."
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
__global__ void cooperative_grid_kernel(const int* in, int* out) {
    // cg::this_grid() 返回当前 cooperative grid 的线程 group, 包含两个 block 的全部 64 个线程.
    auto grid = cg::this_grid();
    // block 0 的 i=0~31,
    // block 1 的 i=32~63,
    // 各线程向 global memory 的 out[i] 写入 i+1.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = in[i];
    // grid.sync() 等待两个 block 的所有线程到达, 并使前面的 global memory 写入对 grid 可见.
    grid.sync();
    // (i+32)%64 读取另一个 block 写入的值, 写入 out[64~127].
    // block 0 的 T0: out[64]=out[32]=33,
    // block 1 的 T0: out[96]=out[0]=1.
    out[64 + i] = out[(i + 32) % 64];
}
int main() {
    int supported = 0, dev = 0, max_blocks = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    // cudaDevAttrCooperativeLaunch 查询当前 GPU 是否支持 cooperative kernel launch.
    CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, dev));
    verify::require(supported);
    // cudaOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, func, blockSize, dynamicSMemSize).
    // 查询每个 SM 能同时驻留的最大 block 数, 每个 block 包含 32 线程, 动态 shared memory 为 0 字节.
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, cooperative_grid_kernel, 32, 0));
    verify::require(max_blocks >= 2);
    int host[128]{}, *p = nullptr;
    int host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    // args 保存每个 kernel 参数在 host 侧的地址, 顺序与 in, out 参数一致.
    void* args[] = {&device_in, &p};
    // cudaLaunchCooperativeKernel(func, gridDim, blockDim, args, sharedMem, stream).
    // 启动 2 个 block, 每个 block 32 线程, 动态 shared memory 为 0, 使用默认 stream.
    // Cooperative launch 支持跨 block 同步, 要求所有 block 能够同时驻留在 GPU.
    CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(cooperative_grid_kernel), dim3(2), dim3(32), args, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, 64, [](int i) { return i + 1; });
    verify::generated(host + 64, 64, [](int i) { return (i + 32) % 64 + 1; });
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_in));
}
