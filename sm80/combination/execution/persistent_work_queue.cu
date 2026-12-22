/* demo-meta
{
  "id": "sm80.combination.execution.persistent_work_queue",
  "title": "Persistent CTA work queue",
  "stage": "sm80",
  "kind": "combination",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Several CTAs claim unique logical work items from one atomic counter until the queue is exhausted."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add",
    "sm80.combination.execution.grid_stride"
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

__global__ void persistent_work_queue_kernel(int* out) {
    if (threadIdx.x == 0) {
        int item;
        // 常驻 CTA 从全局计数器不断领取逻辑任务, 直到队列耗尽.
        // atomicAdd 返回递增前的任务编号, 4 个 CTA 竞争同一计数器但每个编号只由一个 CTA 领取.
        // 每个 CTA 处理多个 item, 最终计数可以超过任务总数 64, 超出的编号用于退出循环.
        while ((item = atomicAdd(out + 64, 1)) < 64) out[item] = item * item;
    }
}
int main() {
    int host[65]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    persistent_work_queue_kernel<<<4, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(64, [&](int i) { return host[i] == i * i; });
    verify::require(host[64] >= 64);

    CUDA_CHECK(cudaFree(device));
}
