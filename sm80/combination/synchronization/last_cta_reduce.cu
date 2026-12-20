/* demo-meta
{
  "id": "sm80.combination.synchronization.last_cta_reduce",
  "title": "Last-arriving CTA reduction",
  "stage": "sm80",
  "kind": "combination",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each CTA publishes one partial and atomically increments a counter; the last CTA combines all disjoint partial results."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add",
    "sm80.cuda.synchronization.threadfence"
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#include <cuda/atomic>
__global__ void last_cta_reduce_kernel(int* values, int* arrivals, int* result) {
    if (threadIdx.x != 0) return;
    values[blockIdx.x] = (blockIdx.x + 1) * 3;
    cuda::atomic_ref<int, cuda::thread_scope_device> count(*arrivals);
    // 通过 acquire-release 到达计数器发布各 block 的部分结果.
    int previous = count.fetch_add(1, cuda::memory_order_acq_rel);
    // 只有最后到达的 CTA 负责合并所有已发布的部分结果.
    if (previous == gridDim.x - 1) {
        int total = 0;
        for (int i = 0; i < gridDim.x; ++i) total += values[i];
        *result = total;
    }
}
int main() {
    int *values = nullptr, *count = nullptr, *result = nullptr, host = 0;
    CUDA_CHECK(cudaMalloc(&values, 4 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&result, sizeof(int)));
    CUDA_CHECK(cudaMemset(count, 0, sizeof(int)));
    last_cta_reduce_kernel<<<4, 32>>>(values, count, result);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&host, result, sizeof(host), cudaMemcpyDeviceToHost));
    verify::require(host == 30);
    CUDA_CHECK(cudaFree(values));
    CUDA_CHECK(cudaFree(count));
    CUDA_CHECK(cudaFree(result));
}
