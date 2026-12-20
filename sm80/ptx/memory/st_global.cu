/* demo-meta
{
  "id": "sm80.ptx.memory.st_global",
  "title": "Global store",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "st.global"
  ],
  "variants": [
    "st.global.u32"
  ],
  "knowledge_points": [
    "st.global writes to an address in global memory."
  ],
  "prerequisites": [
    "sm80.ptx.memory.ld_global"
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

#define ST_GLOBAL_U32(addr, value) asm volatile("st.global.u32 [%0], %1;" ::"l"(addr), "r"(value) : "memory")

__global__ void st_global_kernel(unsigned* out) {
    unsigned value = threadIdx.x + 1;
    // 将一个 32 位 word 写入该 lane 对应的 64 位 global memory 地址.
    ST_GLOBAL_U32(out + threadIdx.x, value);
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    st_global_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return unsigned(i + 1); });
    CUDA_CHECK(cudaFree(device));
}
