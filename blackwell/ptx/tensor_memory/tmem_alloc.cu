/* demo-meta
{
  "id": "blackwell.ptx.tensor_memory.tmem_alloc",
  "title": "Tensor memory allocation",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "tensor_memory",
  "target": "sm_100a",
  "learned": false,
  "primitives": [
    "tcgen05.alloc",
    "tcgen05.relinquish_alloc_permit",
    "tcgen05.dealloc"
  ],
  "variants": [],
  "knowledge_points": [
    "One warp collectively reserves 32 tensor-memory columns, then relinquishes the allocation permit and releases storage."
  ],
  "prerequisites": [
    "sm80.cuda.memory.cvta_generic_to_shared",
    "sm80.cuda.synchronization.syncwarp"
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

#define TCGEN05_ALLOC(addr, cols) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(addr), "n"(cols) : "memory")
#define TCGEN05_RELINQUISH_ALLOC_PERMIT() asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory")
#define TCGEN05_DEALLOC(tmem, cols) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "n"(cols) : "memory")

__global__ void tmem_alloc_kernel(int* out) {
    __shared__ unsigned base;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&base));
    TCGEN05_ALLOC(addr, 32);
    __syncwarp();
    out[threadIdx.x] = (base & 31u) == 0;
    TCGEN05_RELINQUISH_ALLOC_PERMIT();
    TCGEN05_DEALLOC(base, 32);
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    tmem_alloc_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
