/* demo-meta
{
  "id": "blackwell.ptx.numeric.f32x2",
  "title": "Packed FP32 pair SIMD",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "numeric",
  "target": "sm_100a",
  "learned": false,
  "primitives": [
    "mul.f32x2",
    "fma.rn.f32x2"
  ],
  "variants": [],
  "knowledge_points": [
    "Two FP32 products and two fused multiply-adds are computed with independent lanes in a 64-bit register."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.float2_vector",
    "sm80.cuda.numeric.fmaf_rn"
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

#define MUL_F32X2(dst, a, b) asm volatile("mul.f32x2 %0,%1,%2;" : "=l"(dst) : "l"(a), "l"(b))
#define FMA_F32X2(dst, a, b, c) asm volatile("fma.rn.f32x2 %0,%1,%2,%3;" : "=l"(dst) : "l"(a), "l"(b), "l"(c))
__global__ void f32x2_kernel(const float2* in, float2 b, float2 c, float* out) {
    int i = threadIdx.x;
    float2 a = in[i];
    auto pack = [](float2 v) { return (static_cast<unsigned long long>(__float_as_uint(v.y)) << 32) | __float_as_uint(v.x); };
    unsigned long long product, result;
    MUL_F32X2(product, pack(a), pack(b));
    FMA_F32X2(result, pack(a), pack(b), pack(c));
    out[4 * i] = __uint_as_float(unsigned(product));
    out[4 * i + 1] = __uint_as_float(unsigned(product >> 32));
    out[4 * i + 2] = __uint_as_float(unsigned(result));
    out[4 * i + 3] = __uint_as_float(unsigned(result >> 32));
}
int main() {
    float host[128]{}, *device = nullptr;
    float2 host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = make_float2(i + 1, i + 2);
    float2* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    f32x2_kernel<<<1, 32>>>(device_in, make_float2(2, 3), make_float2(1, 4), device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        float x = i / 4 + 1, y = i / 4 + 2;
        return i % 4 == 0 ? 2 * x : i % 4 == 1 ? 3 * y : i % 4 == 2 ? 2 * x + 1 : 3 * y + 4;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
