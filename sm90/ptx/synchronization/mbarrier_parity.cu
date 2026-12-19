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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
#define MBARRIER_ARRIVE_NO_STATE(addr) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(addr) : "memory")
#define MBARRIER_TRY_WAIT_PARITY(done, addr, phase)                        \
    asm volatile(                                                          \
        "{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2;" \
        " selp.u32 %0, 1, 0, p; }"                                         \
        : "=r"(done)                                                       \
        : "r"(addr), "r"(phase)                                            \
        : "memory")

__global__ void mbarrier_parity_kernel(int* out) {
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ int shared[32];
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    if (threadIdx.x == 0) MBARRIER_INIT(addr, 32);
    __syncwarp();
    for (int phase = 0; phase < 2; ++phase) {
        shared[threadIdx.x] = 100 * phase + threadIdx.x;
        MBARRIER_ARRIVE_NO_STATE(addr);
        unsigned done;
        do {
            MBARRIER_TRY_WAIT_PARITY(done, addr, phase);
        } while (!done);
        out[phase * 32 + threadIdx.x] = shared[threadIdx.x ^ 1];
        __syncwarp();
    }
}

int main() {
    int* device = nullptr;
    int host[64]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    mbarrier_parity_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i / 32) * 100 + ((i % 32) ^ 1); });
    CUDA_CHECK(cudaFree(device));
}
