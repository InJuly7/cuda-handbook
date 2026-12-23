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
__global__ void ld_global_v8_kernel(const float* in, float* out) {
    int i = threadIdx.x;
    const float* src = in + 8 * i;
    float a, b, c, d, e, f, g, h;
    LD_V8(a, b, c, d, e, f, g, h, src);
    out[8 * i + 0] = a;
    out[8 * i + 1] = b;
    out[8 * i + 2] = c;
    out[8 * i + 3] = d;
    out[8 * i + 4] = e;
    out[8 * i + 5] = f;
    out[8 * i + 6] = g;
    out[8 * i + 7] = h;
}
int main() {
    float host[256]{}, *device = nullptr;
    float host_in[256];
    for (int i = 0; i < 256; ++i) host_in[i] = i + 1;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    ld_global_v8_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::equal(host, host_in);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
