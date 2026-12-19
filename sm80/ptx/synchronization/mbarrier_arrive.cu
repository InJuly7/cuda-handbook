/* demo-meta
{
  "id": "sm80.ptx.synchronization.mbarrier_arrive",
  "title": "mbarrier arrival and state",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "mbarrier.init",
    "mbarrier.arrive",
    "mbarrier.test_wait",
    "mbarrier.inval"
  ],
  "variants": [
    "mbarrier.init.shared.b64",
    "mbarrier.arrive.shared.b64",
    "mbarrier.test_wait.shared.b64"
  ],
  "knowledge_points": [
    "One arrival per lane completes the phase; test_wait on the state waits for all shared writes."
  ],
  "prerequisites": [
    "sm80.ptx.synchronization.bar_sync",
    "sm80.cuda.memory.cvta_generic_to_shared"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ]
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

__global__ void mbarrier_arrive_kernel(int* out) {
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ int shared[32];
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared.b64 [%0], 32;" ::"r"(address) : "memory");
    __syncwarp();
    shared[threadIdx.x] = threadIdx.x + 1;
    unsigned long long state;
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(address) : "memory");
    unsigned done;
    do {
        asm volatile(
            "{ .reg .pred p; mbarrier.test_wait.shared.b64 p, [%1], %2;"
            " selp.u32 %0, 1, 0, p; }"
            : "=r"(done)
            : "r"(address), "l"(state)
            : "memory");
    } while (!done);
    out[threadIdx.x] = shared[threadIdx.x ^ 1];
    __syncwarp();
    if (threadIdx.x == 0) asm volatile("mbarrier.inval.shared.b64 [%0];" ::"r"(address) : "memory");
}

int main() {
    int* device = nullptr;
    int host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    mbarrier_arrive_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i ^ 1) + 1; });
    check(cudaFree(device));
}
