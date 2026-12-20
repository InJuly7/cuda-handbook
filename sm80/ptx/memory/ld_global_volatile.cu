/* demo-meta
{
  "id": "sm80.ptx.memory.ld_global_volatile",
  "title": "Volatile vector global load",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "ld.volatile.global"
  ],
  "variants": [],
  "knowledge_points": [
    "An aligned vector volatile load preserves four input words in order."
  ],
  "prerequisites": [
    "sm80.ptx.memory.ld_global"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define LD_VOLATILE_V4(a, b, c, d, addr) \
    asm volatile("ld.volatile.global.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(addr) : "memory")
__global__ void ld_global_volatile_kernel(int* out) {
    int i = threadIdx.x;
    int4* input = reinterpret_cast<int4*>(out);
    if (i == 0) input[0] = make_int4(13, 17, 19, 23);
    __syncwarp();
    int a, b, c, d;
    // PTX 的 .volatile 修饰符保留该内存访问, .v4 返回连续的四个 word.
    LD_VOLATILE_V4(a, b, c, d, input);
    if (i == 0) {
        out[4] = a;
        out[5] = b;
        out[6] = c;
        out[7] = d;
    }
}
int main() {
    int host[8]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    ld_global_volatile_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    const int ref[] = {13, 17, 19, 23, 13, 17, 19, 23};
    verify::equal(host, ref);

    CUDA_CHECK(cudaFree(device));
}
