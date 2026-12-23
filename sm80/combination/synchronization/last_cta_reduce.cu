/* demo-meta
{
  "id": "sm80.combination.synchronization.last_cta_reduce",
  "title": "Last-arriving CTA reduction",
  "stage": "sm80",
  "kind": "combination",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": true,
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
__global__ void last_cta_reduce_kernel(const int* in, int* values, int* arrivals, int* result) {
    if (threadIdx.x != 0) return;
    // 每个 CTA (block) 的 T0 写入自己的部分结果, values[0..3] 最终为 [3,6,9,12].
    values[blockIdx.x] = in[blockIdx.x];
    // atomic_ref 引用已分配的 global int (*arrivals), 所有 CTA 操作同一个计数器, 初值为 0.
    // thread_scope_device 指原子同步的作用域覆盖同一个 GPU 上的所有 CTA.
    cuda::atomic_ref<int, cuda::thread_scope_device> count(*arrivals);
    // fetch_add(1, memory_order_acq_rel) 原子加 1, 返回递增前的值 previous.
    // release 发布本 CTA 之前写入的 values[blockIdx.x],
    // acquire 获取上一次原子更新所发布的数据.
    int previous = count.fetch_add(1, cuda::memory_order_acq_rel);
    // 例如某种到达顺序: CTA 2 -> CTA 0 -> CTA 3 -> CTA 1.
    // previous:             0        1        2        3
    // count 更新:           1        2        3        4
    // 每次原子 fetch_add 都读取前一次的写入, acquire/release 沿此链传递所有已发布的 values.
    // previous==gridDim.x-1 (3) 说明自己是最后一个到达者, 此时全部 4 个 values 均可读.
    // 前面 3 个 CTA 直接结束, 最后到达的 CTA 计算 3+6+9+12=30, 因而没有跨 CTA 自旋等待.
    if (previous == gridDim.x - 1) {
        int total = 0;
        for (int i = 0; i < gridDim.x; ++i) total += values[i];
        *result = total;
    }
}
int main() {
    int *values = nullptr, *count = nullptr, *result = nullptr, host = 0;
    int host_in[4];
    for (int i = 0; i < 4; ++i) host_in[i] = (i + 1) * 3;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&values, 4 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&result, sizeof(int)));
    CUDA_CHECK(cudaMemset(count, 0, sizeof(int)));
    last_cta_reduce_kernel<<<4, 32>>>(device_in, values, count, result);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&host, result, sizeof(host), cudaMemcpyDeviceToHost));
    verify::require(host == 30);
    CUDA_CHECK(cudaFree(values));
    CUDA_CHECK(cudaFree(count));
    CUDA_CHECK(cudaFree(result));
    CUDA_CHECK(cudaFree(device_in));
}
