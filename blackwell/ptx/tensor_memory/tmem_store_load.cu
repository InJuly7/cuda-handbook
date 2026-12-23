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
#define TCGEN05_ST_32X32B_X1(addr, R) asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" ::"r"(addr), "r"(R) : "memory")
#define TCGEN05_WAIT_ST() asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory")
#define TCGEN05_LD_32X32B_X1(R, addr) asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(R) : "r"(addr) : "memory")
#define TCGEN05_WAIT_LD() asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory")
#define TCGEN05_DEALLOC(tmem, cols) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "n"(cols) : "memory")

__global__ void tmem_store_load_kernel(const unsigned* in, unsigned* out) {
    __shared__ unsigned base;
    if (threadIdx.x < 32) {
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&base));
        TCGEN05_ALLOC(addr, 32);
        TCGEN05_RELINQUISH_ALLOC_PERMIT();
    }
    __syncthreads();
    unsigned addr = base + ((threadIdx.x / 32) * 32u << 16);
    unsigned value = in[threadIdx.x], result;
    TCGEN05_ST_32X32B_X1(addr, value);
    TCGEN05_WAIT_ST();
    TCGEN05_LD_32X32B_X1(result, addr);
    TCGEN05_WAIT_LD();
    out[threadIdx.x] = result;
    __syncthreads();
    if (threadIdx.x < 32) TCGEN05_DEALLOC(base, 32);
}

int main() {
    unsigned* device = nullptr;
    unsigned host[128]{};
    unsigned host_in[128];
    for (int i = 0; i < 128; ++i) host_in[i] = i + 1;
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    tmem_store_load_kernel<<<1, 128>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return unsigned(i + 1); });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
