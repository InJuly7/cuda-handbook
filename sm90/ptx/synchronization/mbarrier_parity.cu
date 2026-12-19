/* demo-meta
{
  "id": "sm90.ptx.synchronization.mbarrier_parity",
  "title": "mbarrier phase parity",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "mbarrier.try_wait.parity"
  ],
  "variants": [],
  "knowledge_points": [
    "Repeated arrivals complete consecutive phases; try_wait.parity tests the old parity."
  ],
  "prerequisites": [
    "sm80.ptx.synchronization.mbarrier_arrive"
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

__global__ void mbarrier_parity_kernel(int* out) {
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ int shared[32];
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared.b64 [%0], 32;" ::"r"(addr) : "memory");
    __syncwarp();
    for (int phase = 0; phase < 2; ++phase) {
        shared[threadIdx.x] = 100 * phase + threadIdx.x;
        asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(addr) : "memory");
        unsigned done;
        do {
            asm volatile(
                "{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2;"
                " selp.u32 %0, 1, 0, p; }"
                : "=r"(done)
                : "r"(addr), "r"(phase)
                : "memory");
        } while (!done);
        out[phase * 32 + threadIdx.x] = shared[threadIdx.x ^ 1];
        __syncwarp();
    }
}

int main() {
    int* device = nullptr;
    int host[64]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    mbarrier_parity_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i / 32) * 100 + ((i % 32) ^ 1); });
    check(cudaFree(device));
}
