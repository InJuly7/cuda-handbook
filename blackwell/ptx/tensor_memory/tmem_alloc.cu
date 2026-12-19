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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void tmem_alloc_kernel(int* out) {
    __shared__ unsigned base;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&base));
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" ::"r"(addr) : "memory");
    __syncwarp();
    out[threadIdx.x] = (base & 31u) == 0;
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" ::"r"(base) : "memory");
}

int main() {
    int* device = nullptr;
    int host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    tmem_alloc_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    check(cudaFree(device));
}
