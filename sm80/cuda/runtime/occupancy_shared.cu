/* demo-meta
{
  "id": "sm80.cuda.runtime.occupancy_shared",
  "title": "Shared-memory occupancy limits",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "dynamic shared memory occupancy"
  ],
  "variants": [],
  "knowledge_points": [
    "Querying occupancy with different dynamic shared-memory requirements shows that allocating more shared memory cannot increase the residency bound for the same kernel and block size."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.occupancy",
    "sm80.cuda.memory.dynamic_shared",
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    138,
    140,
    164,
    165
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

__global__ void occupancy_shared_kernel(const int* in, int* out) {
    // work 的动态 shared memory 大小由 launch 的第三个参数指定 (字节).
    extern __shared__ int work[];
    work[threadIdx.x] = in[threadIdx.x];
    __syncthreads();
    // t^1 翻转下标的最低 bit, 让相邻 lane 互换数据: 0<->1, 2<->3, ...
    out[threadIdx.x] = work[threadIdx.x ^ 1];
}
int main() {
    int base = 0, more = 0;
    // cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, kernel, blockSize, dynamicSMemSize)
    // 在 host 查询指定 kernel 的理论最大常驻 block 数 (每个 SM), 不会启动 kernel.
    // blockSize=32 表示每个 block 一个 warp,
    // dynamicSMemSize 是每个 block 请求的动态 shared 字节数.
    // base: 32 个线程, 128 B/block (32*sizeof(int));
    // more: 32 个线程, 16 KiB/block.
    // 一个 SM 的 shared memory 总量有限, 每个 block 申请更多时, SM 可同时驻留的 block 数可能减少.
    // 上限也受 SM 的线程数, 寄存器数, block 数等资源约束, 因此只验证 base>=more>0.
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&base, occupancy_shared_kernel, 32, 32 * sizeof(int)));  // 128 B
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&more, occupancy_shared_kernel, 32, 16 * 1024));         // 16 KiB/block.
    verify::require(base >= more && more > 0);
    int host[32]{}, *p = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    // 实际启动 1 个 block, 为其预留 16 KiB 动态 shared memory. 本 kernel 只使用前 32 个 int.
    occupancy_shared_kernel<<<1, 32, 16 * 1024>>>(device_in, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i ^ 1); });
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_in));
}
