/* demo-meta
{
  "id": "sm80.cuda.synchronization.threadfence",
  "title": "Device fence with atomic publication",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__threadfence"
  ],
  "variants": [],
  "knowledge_points": [
    "A release device fence before a relaxed atomic store and an acquire device fence after a relaxed atomic load publish the payload."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add",
    "sm80.cuda.memory.atomic_exch"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "warp_reason": "Separate producer and consumer warps avoid depending on divergent lane forward progress."
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#include <cuda/atomic>
__global__ void threadfence_kernel(int* data) {
    cuda::atomic_ref<int, cuda::thread_scope_device> ready(data[0]);
    if (threadIdx.x == 0) {
        data[1] = 42;
        __threadfence();
        ready.store(1, cuda::memory_order_relaxed);
    } else if (threadIdx.x == 32) {
        while (ready.load(cuda::memory_order_relaxed) == 0) {
        }
        __threadfence();
        data[2] = data[1];
    }
}
int main() {
    int host[3]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    threadfence_kernel<<<1, 64>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::require(host[0] == 1 && host[1] == 42 && host[2] == 42);
    check(cudaFree(device));
}
