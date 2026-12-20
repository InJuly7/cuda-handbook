/* demo-meta
{
  "id": "sm80.ptx.memory.st_shared",
  "title": "Shared store",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "st.shared"
  ],
  "variants": [
    "st.shared.u32"
  ],
  "knowledge_points": [
    "st.shared writes to a shared-memory byte address."
  ],
  "prerequisites": [
    "sm80.ptx.memory.ld_shared"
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

#define ST_SHARED_U32(addr, value) asm volatile("st.shared.u32 [%0], %1;" ::"r"(addr), "r"(value) : "memory")

__global__ void st_shared_kernel(unsigned* out) {
    __shared__ unsigned data[32];
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(data + threadIdx.x));
    // 使用 shared memory 地址写入 32 位值, 随后读取邻居 lane 写入的值.
    ST_SHARED_U32(address, threadIdx.x + 1);
    __syncwarp();
    out[threadIdx.x] = data[threadIdx.x ^ 1];
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    st_shared_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return unsigned((i ^ 1) + 1); });
    CUDA_CHECK(cudaFree(device));
}
