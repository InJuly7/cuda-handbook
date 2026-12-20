/* demo-meta
{
  "id": "sm80.ptx.numeric.sqrt_approx",
  "title": "sqrt.approx.ftz.f32",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "sqrt.approx.ftz.f32"
  ],
  "variants": [],
  "knowledge_points": [
    "The approximate FTZ instruction agrees with a host reference on normal floating-point inputs."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.bitcast"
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

#define SQRT_APPROX_FTZ(dst, src) asm volatile("sqrt.approx.ftz.f32 %0, %1;" : "=f"(dst) : "f"(src))
__global__ void sqrt_approx_kernel(float* out) {
    float x = float((threadIdx.x % 5 + 1) * (threadIdx.x % 5 + 1));
    float result;
    // 使用 .approx.ftz 变体计算近似的单精度平方根.
    SQRT_APPROX_FTZ(result, x);
    out[threadIdx.x] = result;
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    sqrt_approx_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - (float(i % 5 + 1))) < 1e-5f; });

    CUDA_CHECK(cudaFree(device));
}
