/* demo-meta
{
  "id": "sm80.cuda.async.pipeline_intrinsics",
  "title": "CUDA pipeline intrinsics",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "async",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__pipeline_memcpy_async",
    "__pipeline_commit",
    "__pipeline_wait_prior"
  ],
  "variants": [],
  "knowledge_points": [
    "Commit groups multiple asynchronous copies into a batch, and wait_prior selectively waits for committed batches."
  ],
  "prerequisites": [
    "sm80.ptx.async.cp_async"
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
#include <cuda_pipeline.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void pipeline_intrinsics_kernel(const int* in, int* out) {
    __shared__ int tile[3][32];
    int lane = threadIdx.x;
    // __pipeline_memcpy_async(dst, src, size_and_align, zfill=0) 发起 global -> shared 异步拷贝.
    // size_and_align 取 4/8/16 字节, 源和目的地址均按此大小对齐;
    // 默认 zfill=0 表示不填零.

    // 一个 batch 是一次 commit 提交的所有未提交拷贝.
    // batch 0: 每个 lane 发起两次拷贝, 分别写入 tile 的第 0 行和第 1 行.
    __pipeline_memcpy_async(&tile[0][lane], &in[lane], sizeof(int));
    __pipeline_memcpy_async(&tile[1][lane], &in[32 + lane], sizeof(int));
    __pipeline_commit();

    // batch 1: 每个 lane 发起一次拷贝, 写入 tile 的第 2 行.
    __pipeline_memcpy_async(&tile[2][lane], &in[64 + lane], sizeof(int));
    __pipeline_commit();

    // T0 的 3 次拷贝被两次 commit 分成 2 个 batch:
    // batch 0: in[0]  -> tile[0][0], in[32] -> tile[1][0]
    // batch 1: in[64] -> tile[2][0]
    // wait_prior(N) 等待除最近 N 个 batch 外的所有已提交 batch 完成.
    __pipeline_wait_prior(1);
    // batch 0 的两次拷贝均已完成, 计算时 batch 1 可能仍在拷贝.
    out[lane] = tile[0][lane] * 2;
    out[32 + lane] = tile[1][lane] * 2;

    // 等待全部 batch 完成, 此时可以使用 batch 1 的数据.
    __pipeline_wait_prior(0);
    out[64 + lane] = tile[2][lane] * 2;
    // 每个 lane 均读取自己拷贝的数据, 本线程的 wait_prior 已提供所需同步.
}
int main() {
    int host_in[96], host_out[96]{};
    for (int i = 0; i < 96; ++i) host_in[i] = i;
    int *device_in = nullptr, *device_out = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMalloc(&device_out, sizeof(host_out)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));

    pipeline_intrinsics_kernel<<<1, 32>>>(device_in, device_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host_out, device_out, sizeof(host_out), cudaMemcpyDeviceToHost));
    verify::generated(host_out, [](int i) { return i * 2; });

    CUDA_CHECK(cudaFree(device_in));
    CUDA_CHECK(cudaFree(device_out));
}
