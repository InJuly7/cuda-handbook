/* demo-meta
{
  "id": "sm80.ptx.memory.ld_global_cg_vector",
  "title": "Cache-global vector load",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "ld.global.cg.v4"
  ],
  "variants": [],
  "knowledge_points": [
    "A 16-byte vector loaded with .cg returns four independent aligned words."
  ],
  "prerequisites": [
    "sm80.ptx.memory.ld_global",
    "sm80.cuda.memory.vector_load"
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

#define LD_CG_V4(a, b, c, d, addr) \
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(addr) : "memory")
__global__ void ld_global_cg_vector_kernel(int* out) {
    int i = threadIdx.x;
    int4* vector = reinterpret_cast<int4*>(out);
    if (i == 0) vector[0] = make_int4(4, 9, 16, 25);
    __syncwarp();
    int a, b, c, d;
    // .cg 指定全局缓存层, .v4.s32 从 16 字节对齐的地址加载四个 32 位 word.
    LD_CG_V4(a, b, c, d, vector);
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

    ld_global_cg_vector_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        int x = i % 4 + 2;
        return x * x;
    });

    CUDA_CHECK(cudaFree(device));
}
