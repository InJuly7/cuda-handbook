/* demo-meta
{
  "id": "sm80.cuda.async.pipeline_intrinsics",
  "title": "CUDA pipeline intrinsics",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "async",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__pipeline_memcpy_async",
    "__pipeline_commit",
    "__pipeline_wait_prior"
  ],
  "variants": [],
  "knowledge_points": [
    "Per-thread asynchronous copy becomes visible after pipeline commit and wait."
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

__global__ void pipeline_intrinsics_kernel(int* out) {
    __shared__ int tile[32];
    int lane = threadIdx.x;
    out[lane + 32] = lane + 9;
    // 每个线程发起一次从 global memory 到 shared memory 的直接异步拷贝.
    __pipeline_memcpy_async(&tile[lane], &out[lane + 32], sizeof(int));
    __pipeline_commit();
    // 等待当前线程已提交的所有 batch 完成后, 才能读取拷贝结果.
    __pipeline_wait_prior(0);
    __syncwarp();
    out[lane] = tile[lane ^ 1];
}
int main() {
    int host[64]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    pipeline_intrinsics_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return host[i] == (i ^ 1) + 9; });

    CUDA_CHECK(cudaFree(device));
}
