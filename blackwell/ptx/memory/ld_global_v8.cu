/* demo-meta
{
  "id": "blackwell.ptx.memory.ld_global_v8",
  "title": "256-bit aligned global load",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_100a",
  "learned": false,
  "primitives": [
    "ld.global.v8.f32"
  ],
  "variants": [],
  "knowledge_points": [
    "A 32-byte aligned vector load returns eight FP32 registers from one address."
  ],
  "prerequisites": [
    "sm80.ptx.memory.ld_global",
    "sm80.cuda.memory.alignment"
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

#define LD_V8(a, b, c, d, e, f, g, h, addr)                                               \
    asm volatile("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"                       \
                 : "=f"(a), "=f"(b), "=f"(c), "=f"(d), "=f"(e), "=f"(f), "=f"(g), "=f"(h) \
                 : "l"(addr)                                                              \
                 : "memory")
__global__ void ld_global_v8_kernel(float* out) {
    int i = threadIdx.x;
    float* src = out + 8 * i;
    for (int k = 0; k < 8; ++k) src[k] = 8 * i + k + 1;
    float a, b, c, d, e, f, g, h;
    LD_V8(a, b, c, d, e, f, g, h, src);
    out[256 + 8 * i] = a;
    out[257 + 8 * i] = b;
    out[258 + 8 * i] = c;
    out[259 + 8 * i] = d;
    out[260 + 8 * i] = e;
    out[261 + 8 * i] = f;
    out[262 + 8 * i] = g;
    out[263 + 8 * i] = h;
}
int main() {
    float host[512]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    ld_global_v8_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return float(i % 256 + 1); });

    CUDA_CHECK(cudaFree(device));
}
