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
        // CTA 指一个 thread block. 本例启动 4 个 block, 每个 block 的 T0 循环领取任务.
        // out[0..63] 存放任务结果, out[64] 是所有 CTA 共享的下一个任务编号, 初值 0.
        // atomicAdd(out+64,1) 原子递增计数器, 并返回递增前的值, 所以每个编号只会被领取一次.
        // 例如某种调度顺序: CTA 2 取到 0, CTA 0 取到 1, CTA 2 再取到 2, ...
        // item<64 时计算 out[item]=item*item, 每个 CTA 处理多少项由实际调度决定.
        // item>=64 表示无剩余任务, 当前 CTA 退出循环. 4 个 CTA 各额外领取一次, 最终计数为 68.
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
    verify::require(host[64] == 68);

    CUDA_CHECK(cudaFree(device));
}
