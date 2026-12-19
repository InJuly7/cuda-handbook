/* demo-meta
{
  "id": "blackwell.ptx.tensor_memory.tmem_store_load",
  "title": "Tensor memory store/load",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "tensor_memory",
  "target": "sm_100a",
  "learned": false,
  "primitives": [
    "tcgen05.st",
    "tcgen05.ld",
    "tcgen05.wait::st",
    "tcgen05.wait::ld"
  ],
  "variants": [
    "tcgen05.st.sync.aligned.32x32b.x1.b32",
    "tcgen05.ld.sync.aligned.32x32b.x1.b32"
  ],
  "knowledge_points": [
    "Each of four warps owns 32 tensor-memory data paths; async stores and loads are explicitly waited on."
  ],
  "prerequisites": [
    "blackwell.ptx.tensor_memory.tmem_alloc"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ],
  "warp_reason": "Four warps cover all 128 tensor-memory data paths."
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

__global__ void tmem_store_load_kernel(unsigned* out) {
    __shared__ unsigned base;
    if (threadIdx.x < 32) {
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&base));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" ::"r"(addr) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    __syncthreads();
    unsigned addr = base + ((threadIdx.x / 32) * 32u << 16);
    unsigned value = threadIdx.x + 1, result;
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" ::"r"(addr), "r"(value) : "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(result) : "r"(addr) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    out[threadIdx.x] = result;
    __syncthreads();
    if (threadIdx.x < 32) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" ::"r"(base) : "memory");
}

int main() {
    unsigned* device = nullptr;
    unsigned host[128]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    tmem_store_load_kernel<<<1, 128>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return unsigned(i + 1); });
    check(cudaFree(device));
}
