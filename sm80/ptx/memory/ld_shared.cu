/* demo-meta
{
  "id": "sm80.ptx.memory.ld_shared",
  "title": "Shared load",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "ld.shared"
  ],
  "variants": [
    "ld.shared.u32"
  ],
  "knowledge_points": [
    "ld.shared accesses a shared-memory byte address."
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

#define LD_SHARED_U32(value, addr) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(value) : "r"(addr) : "memory")

__global__ void ld_shared_kernel(unsigned* out) {
    __shared__ unsigned data[32];
    data[threadIdx.x] = threadIdx.x + 1;
    __syncwarp();
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(data + threadIdx.x));
    unsigned value;
    // 根据 shared memory 的字节地址加载一个 32 位 word.
    LD_SHARED_U32(value, address);
    out[threadIdx.x] = value;
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    ld_shared_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return unsigned(i + 1); });
    CUDA_CHECK(cudaFree(device));
}
