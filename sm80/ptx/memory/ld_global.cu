/* demo-meta
{
  "id": "sm80.ptx.memory.ld_global",
  "title": "Global load",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "ld.global"
  ],
  "variants": [
    "ld.global.u32"
  ],
  "knowledge_points": [
    "ld.global reads aligned global memory by its 64-bit address."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memcpy"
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

#define LD_GLOBAL_U32(value, addr) asm volatile("ld.global.u32 %0, [%1];" : "=r"(value) : "l"(addr) : "memory")

__global__ void ld_global_kernel(unsigned* out) {
    unsigned value;
    // 加载一个 32 位 word, l 约束传递 64 位 global memory 地址.
    LD_GLOBAL_U32(value, out);
    out[threadIdx.x + 1] = value;
}

int main() {
    unsigned* device = nullptr;
    unsigned host[33]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    unsigned input = 7;
    CUDA_CHECK(cudaMemcpy(device, &input, sizeof(input), cudaMemcpyHostToDevice));
    ld_global_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 7u);
    CUDA_CHECK(cudaFree(device));
}
